import gzip
import json
import random
import statistics
import time

from pathlib import Path

import numpy as np
import habitat

from habitat.config import read_write

from habitat.sims.habitat_simulator.habitat_simulator import HabitatSim

from habitat.datasets.pointnav.pointnav_generator import (
    generate_pointnav_episode,
)

from habitat.datasets.pointnav.pointnav_dataset import (
    PointNavDatasetV1,
)


ROOT = Path.cwd()

NUM_EPISODES = 1000
SEED = 42

MANIFEST = ROOT / "data/manifests/hm3d_scene_splits.json"

SCENE_DATASET = (
    ROOT
    / "data/versioned_data/hm3d-0.2/hm3d/"
    / "hm3d_annotated_basis.scene_dataset_config.json"
)

OUTPUT = (
    ROOT
    / "data/generated/pointnav/phase1a/"
    / "benchmark_1000_per_scene.json"
)


with open(MANIFEST) as f:
    manifest = json.load(f)


training_scenes = manifest["assignments"]["geometry_train"]

# Three representative scenes.
indices = sorted(set([
    0,
    len(training_scenes) // 2,
    len(training_scenes) - 1,
]))

selected_scenes = [
    training_scenes[i] for i in indices
]

results = []

print("=" * 65)
print("POINTNAV GENERATION COST BENCHMARK")
print("=" * 65)

print("Episodes per scene:", NUM_EPISODES)
print("Pilot scenes:", len(selected_scenes))
print("Total pilot episodes:", NUM_EPISODES * len(selected_scenes))


for scene_number, scene in enumerate(selected_scenes, 1):

    scene_start = time.perf_counter()

    np.random.seed(SEED + scene_number)
    random.seed(SEED + scene_number)

    scene_path = (
        ROOT / scene["scene_path"]
    ).resolve()

    navmesh_path = scene_path.with_suffix(".navmesh")

    print("\n" + "-" * 65)
    print(f"SCENE {scene_number}/{len(selected_scenes)}")
    print("Scene ID:", scene["scene_id"])

    sim = None

    try:

        # ------------------------------------------
        # Configure simulator
        # ------------------------------------------

        cfg = habitat.get_config(
            "benchmark/nav/pointnav/pointnav_hm3d.yaml"
        )

        with read_write(cfg):

            cfg.habitat.seed = SEED

            sim_cfg = cfg.habitat.simulator

            sim_cfg.scene = str(scene_path)

            sim_cfg.scene_dataset = str(
                SCENE_DATASET.resolve()
            )

            sim_cfg.default_agent_navmesh = False

            sim_cfg.agents.main_agent.sim_sensors = {}

        # ------------------------------------------
        # Initialize simulator and load navmesh
        # ------------------------------------------

        load_start = time.perf_counter()

        sim = HabitatSim(sim_cfg)

        assert sim.pathfinder.load_nav_mesh(
            str(navmesh_path)
        ), "Navmesh loading failed"

        load_seconds = (
            time.perf_counter() - load_start
        )

        # ------------------------------------------
        # Generate episodes
        # ------------------------------------------

        generation_start = time.perf_counter()

        episodes = list(
            generate_pointnav_episode(
                sim=sim,
                num_episodes=NUM_EPISODES,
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

        assert len(episodes) == NUM_EPISODES

        # Use portable relative scene references.
        for episode in episodes:
            episode.scene_id = scene["scene_path"]

        # ------------------------------------------
        # Measure serialization and compression
        # ------------------------------------------

        serialization_start = time.perf_counter()

        dataset = PointNavDatasetV1()
        dataset.episodes = episodes

        json_data = dataset.to_json()

        compressed = gzip.compress(
            json_data.encode("utf-8"),
            compresslevel=6,
            mtime=0,
        )

        serialization_seconds = (
            time.perf_counter() - serialization_start
        )

        # ------------------------------------------
        # Record results
        # ------------------------------------------

        elapsed = time.perf_counter() - scene_start

        rate = NUM_EPISODES / generation_seconds

        result = {
            "scene_id": scene["scene_id"],
            "episodes": NUM_EPISODES,
            "load_seconds": round(load_seconds, 3),
            "generation_seconds": round(generation_seconds, 3),
            "serialization_seconds": round(serialization_seconds, 3),
            "total_seconds": round(elapsed, 3),
            "episodes_per_second": round(rate, 3),
            "compressed_size_bytes": len(compressed),
        }

        results.append(result)

        print("\nSCENE BENCHMARK RESULTS")
        for key, value in result.items():
            print(f"{key}: {value}")

    finally:

        if sim is not None:
            sim.close()


# ----------------------------------------------
# Extrapolate to all 95 training scenes
# ----------------------------------------------

generation_times = [
    r["generation_seconds"] for r in results
]

scene_times = [
    r["total_seconds"] for r in results
]

storage_sizes = [
    r["compressed_size_bytes"] for r in results
]

mean_generation_rate = (
    NUM_EPISODES * len(results)
    / sum(generation_times)
)

mean_scene_seconds = statistics.mean(scene_times)

estimated_total_seconds = (
    mean_scene_seconds * len(training_scenes)
)

estimated_storage = (
    statistics.mean(storage_sizes)
    * len(training_scenes)
)

summary = {
    "episodes_per_scene": NUM_EPISODES,
    "pilot_scene_count": len(results),
    "pilot_episode_count": NUM_EPISODES * len(results),
    "training_scene_count": len(training_scenes),
    "target_training_episodes": (
        NUM_EPISODES * len(training_scenes)
    ),
    "mean_generation_rate": round(mean_generation_rate, 3),
    "estimated_training_hours": round(
        estimated_total_seconds / 3600, 2
    ),
    "estimated_training_hours_fast": round(
        min(scene_times) * len(training_scenes) / 3600, 2
    ),
    "estimated_training_hours_slow": round(
        max(scene_times) * len(training_scenes) / 3600, 2
    ),
    "estimated_compressed_storage_gb": round(
        estimated_storage / (1024 ** 3), 3
    ),
    "scenes": results,
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT, "w") as f:
    json.dump(summary, f, indent=2)


print("\n" + "=" * 65)
print("FINAL BENCHMARK SUMMARY")
print("=" * 65)

print("Pilot episodes:", summary["pilot_episode_count"])
print("Training target:", summary["target_training_episodes"])

print("Mean generation rate:",
      summary["mean_generation_rate"], "episodes/sec")

print("Estimated training time:",
      summary["estimated_training_hours"], "hours")

print("Estimated time range:",
      summary["estimated_training_hours_fast"],
      "-",
      summary["estimated_training_hours_slow"],
      "hours")

print("Estimated compressed storage:",
      summary["estimated_compressed_storage_gb"], "GB")

print("\nBenchmark report:", OUTPUT)

print("\nPOINTNAV COST BENCHMARK COMPLETED")
