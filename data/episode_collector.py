"""Collect expert navigation episodes from configured Habitat-Sim scenes.

Run from the repository root:
    python -m data.episode_collector --config configs/collector.yaml
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
from typing import Any

import habitat_sim
import numpy as np
import yaml

from data.collector import HabitatDataCollector


class EpisodeCollectionRunner:
    """Collect a fixed number of successful expert episodes per scene."""

    def __init__(self, config_path: str | Path) -> None:
        self.config_path = Path(config_path).resolve()
        if not self.config_path.is_file():
            raise FileNotFoundError(f"Configuration not found: {self.config_path}")

        with self.config_path.open("r", encoding="utf-8") as file:
            root_config = yaml.safe_load(file)

        if not isinstance(root_config, dict) or not isinstance(
            root_config.get("collector"), dict
        ):
            raise ValueError("Expected a top-level 'collector' mapping.")

        self.config: dict[str, Any] = root_config["collector"]
        self.project_root = Path.cwd().resolve()

        output_cfg = self.config["output"]
        manifest_cfg = self.config["manifest"]
        self.output_root = self._resolve_path(output_cfg["root_dir"])
        self.manifest_dir = self._resolve_path(manifest_cfg["directory"])
        self.manifest_path = self.manifest_dir / manifest_cfg["filename"]

        self.episodes_cfg = self.config["episodes"]
        self.per_scene = int(self.episodes_cfg["per_scene"])
        if self.per_scene <= 0:
            raise ValueError("episodes.per_scene must be a positive integer.")

        self.scenes = self.config.get("scenes", [])
        if not self.scenes:
            raise ValueError("Add at least one scene under collector.scenes.")

        self.seed = int(self.config.get("seed", 42))
        self.rng = np.random.default_rng(self.seed)

        self.min_distance = float(
            self.episodes_cfg.get("min_geodesic_distance", 2.0)
        )
        self.max_distance = float(
            self.episodes_cfg.get("max_geodesic_distance", 10.0)
        )
        self.goal_radius = float(self.episodes_cfg.get("goal_radius", 0.25))
        self.max_steps = int(self.episodes_cfg.get("max_steps", 300))
        self.max_sampling_attempts = int(
            self.episodes_cfg.get("max_sampling_attempts", 100)
        )
        self.max_episode_attempts = int(
            self.episodes_cfg.get("max_episode_attempts", 20)
        )

        if self.min_distance < 0 or self.max_distance <= self.min_distance:
            raise ValueError("Invalid minimum/maximum geodesic distance.")
        if self.goal_radius <= 0 or self.max_steps <= 0:
            raise ValueError("goal_radius and max_steps must be positive.")

        self._validate_scene_config()

    def _resolve_path(self, value: str | Path) -> Path:
        path = Path(value)
        if not path.is_absolute():
            path = self.project_root / path
        return path.resolve()

    def _validate_scene_config(self) -> None:
        names: set[str] = set()
        for scene in self.scenes:
            if not isinstance(scene, dict) or not scene.get("name") or not scene.get("path"):
                raise ValueError("Each scene needs non-empty 'name' and 'path' fields.")
            name = str(scene["name"])
            if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
                raise ValueError(f"Unsafe scene name: {name!r}")
            if name in names:
                raise ValueError(f"Duplicate scene name: {name}")
            names.add(name)
            scene_path = self._resolve_path(scene["path"])
            if not scene_path.is_file():
                raise FileNotFoundError(f"Scene file not found: {scene_path}")

    @staticmethod
    def _utc_now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def _load_or_create_manifest(self) -> dict[str, Any]:
        self.manifest_dir.mkdir(parents=True, exist_ok=True)
        self.output_root.mkdir(parents=True, exist_ok=True)

        if self.manifest_path.exists():
            with self.manifest_path.open("r", encoding="utf-8") as file:
                manifest = json.load(file)
            if not isinstance(manifest, dict) or not isinstance(
                manifest.get("episodes"), list
            ):
                raise ValueError(f"Invalid existing manifest: {self.manifest_path}")
            return manifest

        return {
            "schema_version": 1,
            "created_at_utc": self._utc_now(),
            "episodes_per_scene": self.per_scene,
            "target_episode_count": self.per_scene * len(self.scenes),
            "split_strategy": self.config.get("manifest", {}).get(
                "split_strategy", "scene_level"
            ),
            "split_assignment_status": "pending",
            "split_note": (
                f"Split assignment is intentionally pending: the configured "
    		f"{len(self.scenes)} scene groups are kept intact. Assigning "
    		"train/validation/test splits requires more scene groups for "
    		"reliable scene-level evaluation."
            ),
            "episodes": [],
        }

    def _write_manifest(self, manifest: dict[str, Any]) -> None:
        manifest["updated_at_utc"] = self._utc_now()
        manifest["episode_count"] = len(manifest["episodes"])
        temporary = self.manifest_path.with_suffix(
            self.manifest_path.suffix + ".tmp"
        )
        with temporary.open("w", encoding="utf-8") as file:
            json.dump(manifest, file, indent=2)
            file.write("\n")
        os.replace(temporary, self.manifest_path)

    @staticmethod
    def _next_episode_number(manifest: dict[str, Any]) -> int:
        numbers = []
        for item in manifest["episodes"]:
            match = re.fullmatch(r"episode_(\d+)", str(item.get("episode_id", "")))
            if match:
                numbers.append(int(match.group(1)))
        return max(numbers, default=0) + 1

    def _sample_start_goal(self, pathfinder: Any) -> tuple[np.ndarray, np.ndarray, float]:
        for _ in range(self.max_sampling_attempts):
            start = np.asarray(
                pathfinder.get_random_navigable_point(), dtype=np.float32
            )
            goal = np.asarray(
                pathfinder.get_random_navigable_point(), dtype=np.float32
            )

            shortest_path = habitat_sim.ShortestPath()
            shortest_path.requested_start = start
            shortest_path.requested_end = goal

            if not pathfinder.find_path(shortest_path):
                continue

            distance = float(shortest_path.geodesic_distance)
            if self.min_distance <= distance <= self.max_distance:
                return start, goal, distance

        raise RuntimeError(
            "Could not sample a connected start/goal pair within "
            f"[{self.min_distance}, {self.max_distance}] meters after "
            f"{self.max_sampling_attempts} attempts."
        )

    @staticmethod
    def _remaining_distance(
        pathfinder: Any,
        current_position: Any,
        goal: np.ndarray,
    ) -> float:
        path = habitat_sim.ShortestPath()
        path.requested_start = np.asarray(current_position, dtype=np.float32)
        path.requested_end = goal
        if not pathfinder.find_path(path):
            return math.inf
        return float(path.geodesic_distance)

    def _validate_saved_frames(self, episode_dir: Path, frame_count: int) -> None:
        save_cfg = self.episodes_cfg
        expected = [f"{index:06d}" for index in range(frame_count)]

        if save_cfg.get("save_rgb", True):
            actual = sorted(p.stem for p in (episode_dir / "rgb").glob("*.png"))
            if actual != expected:
                raise RuntimeError("Saved RGB frame count/names do not match captures.")

        if save_cfg.get("save_depth", True):
            actual = sorted(p.stem for p in (episode_dir / "depth").glob("*.npy"))
            if actual != expected:
                raise RuntimeError("Saved depth frame count/names do not match captures.")

        if any(
            save_cfg.get(key, True)
            for key in (
                "save_robot_pose",
                "save_camera_pose",
                "save_camera_intrinsics",
            )
        ):
            actual = sorted(p.stem for p in (episode_dir / "poses").glob("*.npz"))
            if actual != expected:
                raise RuntimeError("Saved pose frame count/names do not match captures.")

            with np.load(episode_dir / "poses" / "000000.npz") as pose:
                if save_cfg.get("save_robot_pose", True):
                    if pose["robot_pose"].shape != (4, 4):
                        raise RuntimeError("Invalid saved robot pose shape.")
                if save_cfg.get("save_camera_pose", True):
                    if pose["camera_pose"].shape != (4, 4):
                        raise RuntimeError("Invalid saved camera pose shape.")
                if save_cfg.get("save_camera_intrinsics", True):
                    if pose["camera_intrinsics"].shape != (3, 3):
                        raise RuntimeError("Invalid saved camera intrinsics shape.")

    def _collect_one_episode(
        self,
        collector: HabitatDataCollector,
        scene_name: str,
        scene_path: Path,
        episode_number: int,
    ) -> dict[str, Any]:
        episode_id = f"episode_{episode_number:06d}"
        final_dir = self.output_root / episode_id
        temporary_dir = self.output_root / f".{episode_id}.inprogress"

        if final_dir.exists():
            raise FileExistsError(
                f"{final_dir} already exists but is not being resumed from the manifest."
            )
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)

        last_error: Exception | None = None

        for attempt in range(1, self.max_episode_attempts + 1):
            temporary_dir.mkdir(parents=True, exist_ok=True)
            try:
                start, goal, initial_distance = self._sample_start_goal(
                    collector.sim.pathfinder
                )
                yaw = float(self.rng.uniform(-math.pi, math.pi))
                collector.set_agent_pose(start, yaw_radians=yaw)

                follower = collector.sim.make_greedy_follower(
                    agent_id=0,
                    goal_radius=self.goal_radius,
                )
                planned = follower.find_path(goal)
                if not planned:
                    raise RuntimeError("Greedy follower returned an empty action plan.")

                terminal_sentinel = planned[-1] is None
                executable_actions = [action for action in planned if action is not None]
                if len(executable_actions) > self.max_steps:
                    raise RuntimeError(
                        f"Expert plan has {len(executable_actions)} actions; "
                        f"limit is {self.max_steps}."
                    )

                initial_observation = collector.capture()
                collector.save_observation(initial_observation, temporary_dir, 0)

                executed_actions: list[str] = []
                executed_action_records: list[dict[str, Any]] = []

                blocked_threshold = float(
                    self.episodes_cfg.get(
                        "blocked_movement_threshold_m", 0.01
                    )
                )

                for action in planned:
                    if action is None:
                        break

                    source_position = np.asarray(
                        collector.agent.get_state().position,
                        dtype=np.float32,
                    ).copy()

                    collector.sim.step(action)
                    action_name = str(action)
                    executed_actions.append(action_name)

                    observation = collector.capture()

                    displacement = float(
                        np.linalg.norm(
                            observation["robot_position"] - source_position
                        )
                    )

                    blocked_movement = (
                        action_name == "move_forward"
                        and displacement < blocked_threshold
                    )

                    executed_action_records.append(
                        {
                            "index": len(executed_actions) - 1,
                            "action": action_name,
                            "source_frame": len(executed_actions) - 1,
                            "target_frame": len(executed_actions),
                            "blocked_movement": blocked_movement,
                            "displacement_m": displacement,
                        }
                    )

                    collector.save_observation(
                        observation,
                        temporary_dir,
                        len(executed_actions),
                    )


                final_position = np.asarray(
                    collector.agent.get_state().position, dtype=np.float32
                )
                remaining = self._remaining_distance(
                    collector.sim.pathfinder, final_position, goal
                )
                goal_reached = remaining <= self.goal_radius + 1e-2
                if not goal_reached:
                    raise RuntimeError(
                        "Expert trajectory did not reach the goal; "
                        f"remaining geodesic distance={remaining:.4f} m."
                    )

                frame_count = len(executed_actions) + 1
                self._validate_saved_frames(temporary_dir, frame_count)

                if self.episodes_cfg.get("save_expert_actions", True):
                    action_records = executed_action_records
                    actions_payload = {
                        "episode_id": episode_id,
                        "scene_name": scene_name,
                        "action_alignment": (
                            "Action i is applied after frame i and produces frame i+1."
                        ),
                        "planned_action_count": len(executable_actions),
                        "executed_action_count": len(executed_actions),
                        "follower_terminal_sentinel": terminal_sentinel,
                        "actions": action_records,
                    }
                    with (temporary_dir / "actions.json").open(
                        "w", encoding="utf-8"
                    ) as file:
                        json.dump(actions_payload, file, indent=2)
                        file.write("\n")

                sensor_cfg = self.config["sensors"]
                metadata = {
                    "episode_id": episode_id,
                    "scene_name": scene_name,
                    "scene_path": str(scene_path),
                    "start_position": start.tolist(),
                    "goal_position": goal.tolist(),
                    "initial_geodesic_distance_m": initial_distance,
                    "final_position": final_position.tolist(),
                    "remaining_geodesic_distance_m": remaining,
                    "goal_radius_m": self.goal_radius,
                    "goal_reached": True,
                    "frame_count": frame_count,
                    "action_count": len(executed_actions),
                    "initial_yaw_radians": yaw,
                    "rgb_resolution_hw": [
                        int(sensor_cfg["rgb"]["height"]),
                        int(sensor_cfg["rgb"]["width"]),
                    ],
                    "depth_resolution_hw": [
                        int(sensor_cfg["depth"]["height"]),
                        int(sensor_cfg["depth"]["width"]),
                    ],
                    "hfov_degrees": float(sensor_cfg["hfov"]),
                    "coordinate_system": self.config.get("geometry", {}).get(
                        "coordinate_system", "habitat"
                    ),
                    "pose_representation": self.config.get("geometry", {}).get(
                        "pose_representation", "4x4_matrix"
                    ),
                    "depth_units": self.config.get("geometry", {}).get(
                        "depth_units", "meters"
                    ),
                    "collection_attempt": attempt,
                    "created_at_utc": self._utc_now(),
                }

                if self.episodes_cfg.get("save_episode_metadata", True):
                    with (temporary_dir / "metadata.json").open(
                        "w", encoding="utf-8"
                    ) as file:
                        json.dump(metadata, file, indent=2)
                        file.write("\n")

                os.replace(temporary_dir, final_dir)

                return {
                    "episode_id": episode_id,
                    "scene_name": scene_name,
                    "scene_path": str(scene_path),
                    "episode_dir": final_dir.relative_to(self.project_root).as_posix(),
                    "frame_count": frame_count,
                    "action_count": len(executed_actions),
                    "initial_geodesic_distance_m": initial_distance,
                    "remaining_geodesic_distance_m": remaining,
                    "goal_reached": True,
                    "split": None,
                }

            except Exception as error:
                last_error = error
                if temporary_dir.exists():
                    shutil.rmtree(temporary_dir)
                if attempt == self.max_episode_attempts:
                    break

        raise RuntimeError(
            f"Failed to collect {episode_id} for scene {scene_name!r} after "
            f"{self.max_episode_attempts} attempts. Last error: {last_error}"
        ) from last_error

    def run(self) -> dict[str, Any]:
        """Collect the configured number of successful episodes for every scene."""
        manifest = self._load_or_create_manifest()
        next_number = self._next_episode_number(manifest)

        for scene_cfg in self.scenes:
            scene_name = str(scene_cfg["name"])
            scene_path = self._resolve_path(scene_cfg["path"])

            existing_for_scene = sum(
                1 for item in manifest["episodes"]
                if item.get("scene_name") == scene_name
            )
            if existing_for_scene > self.per_scene:
                raise ValueError(
                    f"Manifest already has {existing_for_scene} episodes for "
                    f"{scene_name}; configured target is {self.per_scene}."
                )
            remaining = self.per_scene - existing_for_scene
            if remaining == 0:
                print(f"[skip] {scene_name}: already has {self.per_scene} episodes.")
                continue

            print(f"\n=== Scene: {scene_name} ({remaining} episode(s) remaining) ===")
            with HabitatDataCollector(
                scene_path=scene_path,
                config_path=self.config_path,
            ) as collector:
                for _ in range(remaining):
                    entry = self._collect_one_episode(
                        collector=collector,
                        scene_name=scene_name,
                        scene_path=scene_path,
                        episode_number=next_number,
                    )
                    manifest["episodes"].append(entry)
                    self._write_manifest(manifest)
                    print(
                        f"[saved] {entry['episode_id']} | {scene_name} | "
                        f"{entry['frame_count']} frames | "
                        f"{entry['action_count']} actions"
                    )
                    next_number += 1

        expected_total = self.per_scene * len(self.scenes)
        if len(manifest["episodes"]) != expected_total:
            raise RuntimeError(
                f"Manifest has {len(manifest['episodes'])} episodes; "
                f"expected {expected_total}."
            )

        self._write_manifest(manifest)
        print(f"\nCollection complete: {expected_total} episodes.")
        print(f"Episode directory: {self.output_root}")
        print(f"Manifest: {self.manifest_path}")
        print(
            "Scene-level split assignment remains pending because only "
            f"{len(self.scenes)} scene groups are configured."
        )
        return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect RGB-D navigation episodes from Habitat-Sim scenes."
    )
    parser.add_argument(
        "--config",
        default="configs/collector.yaml",
        help="Path to collector YAML configuration (default: configs/collector.yaml).",
    )
    args = parser.parse_args()

    runner = EpisodeCollectionRunner(args.config)
    runner.run()


if __name__ == "__main__":
    main()
