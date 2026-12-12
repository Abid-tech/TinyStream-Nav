import argparse
import gzip
import hashlib
import json
import os
import random
import statistics
import time
import zlib

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import habitat
import habitat_sim

from habitat.config import read_write
from habitat.sims.habitat_simulator.habitat_simulator import HabitatSim
from habitat.datasets.pointnav.pointnav_generator import (
    generate_pointnav_episode,
)
from habitat.datasets.pointnav.pointnav_dataset import PointNavDatasetV1


ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = ROOT / "data"
OUTPUT_ROOT = DATA_ROOT / "generated/pointnav/phase1a"

SPLITS = {
    "train": {
        "assignment": "geometry_train",
        "episodes": 1000,
        "expected_scenes": 95,
    },
    "validation": {
        "assignment": "geometry_validation_holdout",
        "episodes": 50,
        "expected_scenes": 5,
    },
    "test": {
        "assignment": "geometry_test",
        "episodes": 50,
        "expected_scenes": 90,
    },
}

EXCLUDED_KEY = "development_excluded"
EXPECTED_EXCLUDED = 10

GENERATION_PARAMETERS = {
    "is_gen_shortest_path": False,
    "closest_dist_limit": 1.0,
    "furthest_dist_limit": 30.0,
    "geodesic_to_euclid_min_ratio": 1.1,
    "number_retries_per_target": 50,
}

MANIFEST_PATH = (
    DATA_ROOT / "manifests/hm3d_scene_splits.json"
)

SCENE_DATASET_PATH = (
    DATA_ROOT
    / "versioned_data/hm3d-0.2/hm3d/"
    / "hm3d_annotated_basis.scene_dataset_config.json"
).resolve()

RUN_MANIFEST_PATH = (
    OUTPUT_ROOT / "manifests/generation_manifest.json"
)

SUMMARY_PATH = (
    OUTPUT_ROOT / "manifests/dataset_summary.json"
)


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = path.with_name(path.name + ".tmp")

    temp_path.write_bytes(content)

    os.replace(temp_path, path)


def atomic_write_json(path, data):
    content = (
        json.dumps(data, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")

    atomic_write(path, content)


def load_manifest():

    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)

    assignments = manifest["assignments"]

    expected = {
        "geometry_train": 95,
        "geometry_validation_holdout": 5,
        "geometry_test": 90,
        "development_excluded": 10,
    }

    seen = set()

    for key, count in expected.items():

        if key not in assignments:
            raise RuntimeError(
                f"Missing manifest assignment: {key}"
            )

        scenes = assignments[key]

        if len(scenes) != count:
            raise RuntimeError(
                f"{key}: expected {count} scenes, "
                f"found {len(scenes)}"
            )

        for scene in scenes:

            scene_id = scene["scene_id"]

            if scene_id in seen:
                raise RuntimeError(
                    f"Duplicate scene assignment: {scene_id}"
                )

            seen.add(scene_id)

    return manifest


def get_scene_seed(base_seed, scene_id):

    scene_hash = zlib.crc32(
        scene_id.encode("utf-8")
    )

    return (
        base_seed + scene_hash
    ) % (2**32 - 1)


def validate_scene_assets(scene):

    scene_path = (
        ROOT / scene["scene_path"]
    ).resolve()

    navmesh_path = scene_path.with_suffix(".navmesh")

    if not scene_path.is_file():
        raise FileNotFoundError(scene_path)

    if not navmesh_path.is_file():
        raise FileNotFoundError(navmesh_path)

    return scene_path, navmesh_path


def validate_dataset_json(
    json_text,
    expected_count,
    expected_scene_path,
):

    dataset = PointNavDatasetV1()
    dataset.from_json(json_text)

    episodes = dataset.episodes

    if len(episodes) != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} episodes, "
            f"found {len(episodes)}"
        )

    episode_ids = set()

    for ep in episodes:

        if ep.scene_id != expected_scene_path:
            raise RuntimeError(
                f"Incorrect scene ID: {ep.scene_id}"
            )

        if ep.episode_id in episode_ids:
            raise RuntimeError(
                f"Duplicate episode ID: {ep.episode_id}"
            )

        episode_ids.add(ep.episode_id)

        if len(ep.start_position) != 3:
            raise RuntimeError("Invalid start position")

        if not ep.goals:
            raise RuntimeError("Missing episode goal")

        if len(ep.goals[0].position) != 3:
            raise RuntimeError("Invalid goal position")

        start = np.asarray(
            ep.start_position, dtype=np.float64
        )

        goal = np.asarray(
            ep.goals[0].position, dtype=np.float64
        )

        if not np.isfinite(start).all():
            raise RuntimeError("Non-finite start position")

        if not np.isfinite(goal).all():
            raise RuntimeError("Non-finite goal position")

    restored_json = dataset.to_json()

    if json.loads(restored_json) != json.loads(json_text):
        raise RuntimeError("JSON round-trip mismatch")

    return dataset


def get_output_paths(split, scene_id):

    output_dir = OUTPUT_ROOT / split

    output_path = (
        output_dir / f"{scene_id}.json.gz"
    )

    metadata_path = (
        output_dir / f"{scene_id}.meta.json"
    )

    return output_path, metadata_path


def verify_existing_output(
    output_path,
    metadata_path,
    split,
    scene,
    count,
    seed,
    base_seed,
):

    if not output_path.exists() and not metadata_path.exists():
        return None

    if not output_path.is_file() or not metadata_path.is_file():
        raise RuntimeError(
            f"Incomplete existing output for {scene['scene_id']}. "
            "Use --force to regenerate this scene."
        )

    with open(metadata_path) as f:
        metadata = json.load(f)

    expected_metadata = {
        "schema_version": 1,
        "split": split,
        "scene_id": scene["scene_id"],
        "scene_path": scene["scene_path"],
        "episodes": count,
        "seed": seed,
        "base_seed": base_seed,
        "generation_parameters": GENERATION_PARAMETERS,
    }

    for key, expected_value in expected_metadata.items():

        if metadata.get(key) != expected_value:
            raise RuntimeError(
                f"Existing metadata mismatch for "
                f"{scene['scene_id']}: {key}. "
                "Use --force to regenerate."
            )

    compressed = output_path.read_bytes()

    digest = hashlib.sha256(compressed).hexdigest()

    if digest != metadata["compressed_sha256"]:
        raise RuntimeError(
            f"Compressed file checksum mismatch: {output_path}"
        )

    json_text = gzip.decompress(compressed).decode("utf-8")

    validate_dataset_json(
        json_text,
        count,
        scene["scene_path"],
    )

    return metadata


def create_simulator(scene_path, seed):

    cfg = habitat.get_config(
        "benchmark/nav/pointnav/pointnav_hm3d.yaml"
    )

    with read_write(cfg):

        cfg.habitat.seed = int(seed)

        sim_cfg = cfg.habitat.simulator

        sim_cfg.scene = str(scene_path)

        sim_cfg.scene_dataset = str(SCENE_DATASET_PATH)

        sim_cfg.default_agent_navmesh = False

        sim_cfg.agents.main_agent.sim_sensors = {}

    return HabitatSim(sim_cfg)


def generate_scene(
    split,
    scene,
    count,
    base_seed,
    force=False,
):

    scene_id = scene["scene_id"]
    scene_relative_path = scene["scene_path"]

    output_path, metadata_path = get_output_paths(
        split, scene_id
    )

    seed = get_scene_seed(base_seed, scene_id)

    print("\n" + "=" * 65)
    print(f"SPLIT: {split}")
    print(f"SCENE: {scene_id}")
    print(f"TARGET EPISODES: {count}")
    print(f"SEED: {seed}")
    print("=" * 65)

    scene_path, navmesh_path = validate_scene_assets(scene)

    if not force:

        existing = verify_existing_output(
            output_path,
            metadata_path,
            split,
            scene,
            count,
            seed,
            base_seed,
        )

        if existing is not None:

            print("STATUS: VERIFIED EXISTING DATASET - SKIPPED")

            record = dict(existing)
            record["status"] = "verified_existing"

            return record

    np.random.seed(seed)
    random.seed(seed)

    scene_start = time.perf_counter()

    sim = None

    try:

        # ------------------------------------------
        # Initialize simulator and load navmesh
        # ------------------------------------------

        load_start = time.perf_counter()

        sim = create_simulator(scene_path, seed)

        if not sim.pathfinder.load_nav_mesh(str(navmesh_path)):
            raise RuntimeError(
                f"Navmesh loading failed: {scene_id}"
            )

        load_seconds = time.perf_counter() - load_start

        print(f"Navmesh loaded in {load_seconds:.3f} seconds")

        # ------------------------------------------
        # Generate PointNav episodes
        # ------------------------------------------

        generation_start = time.perf_counter()

        episodes = list(
            generate_pointnav_episode(
                sim=sim,
                num_episodes=count,
                is_gen_shortest_path=False,
                closest_dist_limit=1.0,
                furthest_dist_limit=30.0,
                geodesic_to_euclid_min_ratio=1.1,
                number_retries_per_target=50,
            )
        )

        generation_seconds = (
            time.perf_counter() - generation_start
        )

        if len(episodes) != count:
            raise RuntimeError(
                f"Incorrect generated episode count: {len(episodes)}"
            )

        print(
            f"Generated {len(episodes)} episodes "
            f"in {generation_seconds:.3f} seconds"
        )

        # ------------------------------------------
        # Validate positions and path distances
        # ------------------------------------------

        validation_start = time.perf_counter()

        distances = []

        for ep in episodes:

            start = ep.start_position
            goal = ep.goals[0].position

            if not sim.is_navigable(start):
                raise RuntimeError(
                    f"Invalid start position: {ep.episode_id}"
                )

            if not sim.is_navigable(goal):
                raise RuntimeError(
                    f"Invalid goal position: {ep.episode_id}"
                )

            distance = sim.geodesic_distance(
                start, [goal]
            )

            if not np.isfinite(distance) or distance <= 0:
                raise RuntimeError(
                    f"Invalid geodesic distance: {ep.episode_id}"
                )

            recorded = float(ep.info["geodesic_distance"])

            if abs(distance - recorded) > 1e-3:
                raise RuntimeError(
                    f"Geodesic distance mismatch: {ep.episode_id}"
                )

            distances.append(float(distance))

            # Keep the manifest's portable relative path.
            ep.scene_id = scene_relative_path

        validation_seconds = (
            time.perf_counter() - validation_start
        )

        # ------------------------------------------
        # Serialize and round-trip validate
        # ------------------------------------------

        serialization_start = time.perf_counter()

        dataset = PointNavDatasetV1()
        dataset.episodes = episodes

        json_text = dataset.to_json()

        validate_dataset_json(
            json_text,
            count,
            scene_relative_path,
        )

        compressed = gzip.compress(
            json_text.encode("utf-8"),
            compresslevel=6,
            mtime=0,
        )

        serialization_seconds = (
            time.perf_counter() - serialization_start
        )

        # ------------------------------------------
        # Save compressed dataset atomically
        # ------------------------------------------

        compressed_sha256 = hashlib.sha256(
            compressed
        ).hexdigest()

        atomic_write(output_path, compressed)

        total_seconds = time.perf_counter() - scene_start

        metadata = {
            "schema_version": 1,
            "status": "generated",
            "split": split,
            "scene_id": scene_id,
            "scene_path": scene_relative_path,
            "episodes": count,
            "base_seed": base_seed,
            "seed": seed,
            "generation_parameters": GENERATION_PARAMETERS,
            "habitat_sim_version": habitat_sim.__version__,
            "load_seconds": round(load_seconds, 3),
            "generation_seconds": round(generation_seconds, 3),
            "validation_seconds": round(validation_seconds, 3),
            "serialization_seconds": round(serialization_seconds, 3),
            "total_seconds": round(total_seconds, 3),
            "episodes_per_second": round(
                count / generation_seconds, 3
            ),
            "min_geodesic_distance": round(min(distances), 4),
            "max_geodesic_distance": round(max(distances), 4),
            "mean_geodesic_distance": round(
                statistics.mean(distances), 4
            ),
            "compressed_size_bytes": len(compressed),
            "compressed_sha256": compressed_sha256,
            "generated_at_utc": datetime.now(
                timezone.utc
            ).isoformat(),
        }

        atomic_write_json(metadata_path, metadata)

        print("\nSCENE RESULT")
        print("Episodes:", count)
        print("Generation time:", generation_seconds)
        print("Episodes/second:", metadata["episodes_per_second"])
        print("Compressed size:", len(compressed), "bytes")
        print("Output:", output_path)
        print("STATUS: PASSED")

        return metadata

    finally:

        if sim is not None:
            sim.close()


def update_summary(assignments, run_manifest):

    summary = {
        "schema_version": 1,
        "dataset": "HM3D PointNav",
        "settings": run_manifest["settings"],
        "splits": {},
    }

    total_episodes = 0
    total_bytes = 0

    for split, config in SPLITS.items():

        scenes = assignments[config["assignment"]]

        completed = 0
        episodes = 0
        compressed_bytes = 0

        for scene in scenes:

            output_path, metadata_path = get_output_paths(
                split, scene["scene_id"]
            )

            if not output_path.is_file() or not metadata_path.is_file():
                continue

            with open(metadata_path) as f:
                metadata = json.load(f)

            if (
                metadata.get("episodes") != config["episodes"]
                or metadata.get("scene_id") != scene["scene_id"]
                or metadata.get("split") != split
            ):
                continue

            completed += 1
            episodes += metadata["episodes"]
            compressed_bytes += metadata["compressed_size_bytes"]

        complete = completed == len(scenes) and episodes == (
            len(scenes) * config["episodes"]
        )

        summary["splits"][split] = {
            "expected_scenes": len(scenes),
            "completed_scenes": completed,
            "episodes_per_scene": config["episodes"],
            "completed_episodes": episodes,
            "target_episodes": len(scenes) * config["episodes"],
            "compressed_size_bytes": compressed_bytes,
            "complete": complete,
        }

        total_episodes += episodes
        total_bytes += compressed_bytes

    summary["excluded_scenes"] = len(
        assignments[EXCLUDED_KEY]
    )

    summary["total_completed_episodes"] = total_episodes
    summary["total_compressed_size_bytes"] = total_bytes

    summary["all_splits_complete"] = all(
        item["complete"]
        for item in summary["splits"].values()
    )

    atomic_write_json(SUMMARY_PATH, summary)

    return summary


def main():

    parser = argparse.ArgumentParser(
        description="Resumable HM3D PointNav dataset generator"
    )

    parser.add_argument(
        "--splits",
        nargs="+",
        choices=list(SPLITS.keys()),
        default=["train", "validation", "test"],
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate existing scene datasets",
    )

    args = parser.parse_args()

    manifest = load_manifest()
    assignments = manifest["assignments"]

    if not SCENE_DATASET_PATH.is_file():
        raise FileNotFoundError(SCENE_DATASET_PATH)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    RUN_MANIFEST_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    if RUN_MANIFEST_PATH.exists():

        with open(RUN_MANIFEST_PATH) as f:
            run_manifest = json.load(f)

        if run_manifest.get("schema_version") != 1:
            raise RuntimeError("Unsupported run manifest version")

    else:

        run_manifest = {
            "schema_version": 1,
            "dataset": "HM3D PointNav",
            "scenes": {},
        }

    run_manifest["settings"] = {
        "base_seed": args.seed,
        "generation_parameters": GENERATION_PARAMETERS,
        "episodes_per_scene": {
            key: value["episodes"]
            for key, value in SPLITS.items()
        },
        "habitat_sim_version": habitat_sim.__version__,
    }

    atomic_write_json(RUN_MANIFEST_PATH, run_manifest)

    print("\n===== HM3D POINTNAV PRODUCTION GENERATION =====")

    for split in args.splits:

        config = SPLITS[split]

        scenes = assignments[config["assignment"]]

        print(f"\nStarting split: {split}")
        print("Scenes:", len(scenes))
        print("Episodes per scene:", config["episodes"])

        for index, scene in enumerate(scenes, 1):

            print(
                f"\nProgress: {index}/{len(scenes)} "
                f"({split})"
            )

            record = generate_scene(
                split=split,
                scene=scene,
                count=config["episodes"],
                base_seed=args.seed,
                force=args.force,
            )

            key = f"{split}/{scene['scene_id']}"

            record["status"] = record.get(
                "status", "generated"
            )

            run_manifest["scenes"][key] = record

            # Persist progress after every scene.
            atomic_write_json(
                RUN_MANIFEST_PATH,
                run_manifest,
            )

            summary = update_summary(
                assignments, run_manifest
            )

            print(
                "\nCompleted episodes across all splits:",
                summary["total_completed_episodes"],
            )

    summary = update_summary(assignments, run_manifest)

    print("\n" + "=" * 65)
    print("PRODUCTION GENERATION SUMMARY")
    print("=" * 65)

    for split, result in summary["splits"].items():

        print(f"\n{split.upper()}")
        print(
            f"Scenes: {result['completed_scenes']}/"
            f"{result['expected_scenes']}"
        )
        print(
            f"Episodes: {result['completed_episodes']}/"
            f"{result['target_episodes']}"
        )
        print(
            f"Complete: {result['complete']}"
        )

    print("\nTotal completed episodes:",
          summary["total_completed_episodes"])

    print("Summary:", SUMMARY_PATH)
    print("Run manifest:", RUN_MANIFEST_PATH)

    if summary["all_splits_complete"]:
        print("\nALL PRODUCTION DATASETS GENERATED")
    else:
        print("\nSELECTED GENERATION RUN COMPLETED")
        print("Some splits remain pending.")

if __name__ == "__main__":
    main()
