
from pathlib import Path
from copy import deepcopy
import json
import os
import yaml

ROOT = Path.cwd()

BASE_CONFIG = ROOT / "configs/collector.yaml"
SPLIT_FILE = ROOT / "data/manifests/hm3d_scene_splits.json"

EPISODES_PER_SCENE = 5

JOBS = {
    "geometry_train": {
        "expected_scenes": 95,
        "config": "configs/collector_hm3d_train_geometry.yaml",
        "output": "data/raw/hm3d_train_geometry/episodes",
        "manifest": "data/manifests/hm3d_train_geometry",
    },
    "geometry_validation_holdout": {
        "expected_scenes": 5,
        "config": "configs/collector_hm3d_train_holdout.yaml",
        "output": "data/raw/hm3d_train_holdout/episodes",
        "manifest": "data/manifests/hm3d_train_holdout",
    },
    "geometry_test": {
        "expected_scenes": 90,
        "config": "configs/collector_hm3d_val_geometry.yaml",
        "output": "data/raw/hm3d_val_geometry/episodes",
        "manifest": "data/manifests/hm3d_val_geometry",
    },
}


def main():
    with BASE_CONFIG.open() as f:
        base = yaml.safe_load(f)

    with SPLIT_FILE.open() as f:
        splits = json.load(f)

    assignments = splits["assignments"]

    assert splits["dataset_version"] == "v0.2"

    all_ids = []

    prepared = []

    for group, job in JOBS.items():
        scenes = assignments[group]

        assert len(scenes) == job["expected_scenes"], (
            f"{group}: unexpected scene count"
        )

        scene_configs = []

        for item in scenes:
            scene_id = item["scene_id"]
            scene_path = ROOT / item["scene_path"]
            navmesh_path = scene_path.with_suffix(".navmesh")

            if not scene_path.is_file():
                raise FileNotFoundError(scene_path)

            if not navmesh_path.is_file():
                raise FileNotFoundError(navmesh_path)

            scene_configs.append({
                "name": f"hm3d_{scene_id}",
                "path": item["scene_path"],
            })

            all_ids.append(scene_id)

        config = deepcopy(base)
        collector = config["collector"]

        collector["scenes"] = scene_configs
        collector["episodes"]["per_scene"] = EPISODES_PER_SCENE

        collector["output"]["root_dir"] = job["output"]

        collector["manifest"]["directory"] = job["manifest"]
        collector["manifest"]["filename"] = "manifest.json"
        collector["manifest"]["split_strategy"] = "scene_level"

        config_path = ROOT / job["config"]
        output_root = ROOT / job["output"]
        manifest_path = (
            ROOT / job["manifest"] / "manifest.json"
        )

        # Never overwrite an existing configuration or collection.
        if config_path.exists():
            raise FileExistsError(config_path)

        if manifest_path.exists():
            raise FileExistsError(manifest_path)

        existing_episodes = (
            list(output_root.glob("episode_*"))
            if output_root.exists()
            else []
        )

        if existing_episodes:
            raise FileExistsError(
                f"Existing episodes found in {output_root}"
            )

        prepared.append((config_path, config, job, len(scenes)))

    # All 190 selected scenes must be unique.
    assert len(all_ids) == len(set(all_ids)), (
        "Duplicate scene IDs detected!"
    )

    # Write configurations only after all preflight checks pass.
    for config_path, config, job, scene_count in prepared:
        config_path.parent.mkdir(parents=True, exist_ok=True)

        temporary = config_path.with_suffix(".yaml.tmp")

        with temporary.open("w") as f:
            yaml.safe_dump(
                config,
                f,
                sort_keys=False,
                allow_unicode=True,
            )

        os.replace(temporary, config_path)

        # Verify the saved YAML.
        with config_path.open() as f:
            verified = yaml.safe_load(f)["collector"]

        assert len(verified["scenes"]) == scene_count
        assert verified["episodes"]["per_scene"] == 5
        assert verified["output"]["root_dir"] == job["output"]

        print("\nCreated:", config_path.relative_to(ROOT))
        print("Scenes:", scene_count)
        print("Episodes per scene:", EPISODES_PER_SCENE)
        print("Target episodes:", scene_count * EPISODES_PER_SCENE)
        print("Output:", job["output"])
        print("Manifest:", job["manifest"] + "/manifest.json")

    print("\n========================================")
    print("HM3D GEOMETRY CONFIGURATION: PASSED")
    print("Total unique scenes:", len(all_ids))
    print("Total target episodes:", len(all_ids) * 5)
    print("========================================")


if __name__ == "__main__":
    main()
