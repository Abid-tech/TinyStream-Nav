"""Habitat-Sim RGB-D collection primitives for TinyStream-Nav."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import habitat_sim
import magnum as mn
import numpy as np
import quaternion
import yaml
from PIL import Image


class HabitatDataCollector:
    """Capture synchronized RGB-D observations and world-frame poses."""

    def __init__(
        self,
        scene_path: str | Path,
        config_path: str | Path = "configs/collector.yaml",
    ) -> None:
        self.scene_path = Path(scene_path).resolve()
        self.config_path = Path(config_path)
        self.config = self._load_config()

        if not self.scene_path.is_file():
            raise FileNotFoundError(f"Scene not found: {self.scene_path}")

        self.sim: habitat_sim.Simulator | None = None
        self.agent: Any = None
        self.camera_intrinsics: np.ndarray | None = None

    def _load_config(self) -> dict[str, Any]:
        """Load and validate the collector YAML configuration."""
        if not self.config_path.is_file():
            raise FileNotFoundError(
                f"Collector configuration not found: {self.config_path}"
            )

        with self.config_path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        if not isinstance(config, dict) or not isinstance(config.get("collector"), dict):
            raise ValueError("Expected a top-level 'collector' mapping.")

        return config["collector"]

    @staticmethod
    def _compute_camera_intrinsics(
        width: int,
        height: int,
        hfov_deg: float,
    ) -> np.ndarray:
        """Compute pinhole intrinsics from image size and horizontal FOV."""
        if width <= 0 or height <= 0:
            raise ValueError("Camera width and height must be positive.")
        if not 0.0 < hfov_deg < 180.0:
            raise ValueError("Horizontal FOV must be between 0 and 180 degrees.")

        hfov_rad = math.radians(hfov_deg)
        fx = (width / 2.0) / math.tan(hfov_rad / 2.0)
        # Square pixels imply fx == fy. Habitat derives vertical FOV from aspect ratio.
        fy = fx
        cx = width / 2.0
        cy = height / 2.0

        return np.asarray(
            [
                [fx, 0.0, cx],
                [0.0, fy, cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _pose_matrix(position: Any, rotation: Any) -> np.ndarray:
        """Build a 4x4 world-from-local homogeneous transform."""
        matrix = np.eye(4, dtype=np.float32)
        matrix[:3, :3] = np.asarray(
            quaternion.as_rotation_matrix(rotation), dtype=np.float32
        )
        matrix[:3, 3] = np.asarray(position, dtype=np.float32)
        return matrix

    def start(self) -> None:
        """Initialize Habitat-Sim and its aligned RGB and depth sensors."""
        if self.sim is not None:
            return

        sensor_config = self.config["sensors"]
        rgb_data = sensor_config["rgb"]
        depth_data = sensor_config["depth"]

        hfov_deg = float(sensor_config["hfov"])
        hfov = mn.Deg(hfov_deg)
        camera_height = float(sensor_config.get("camera_height", 1.5))

        rgb_resolution = (int(rgb_data["height"]), int(rgb_data["width"]))
        depth_resolution = (int(depth_data["height"]), int(depth_data["width"]))
        if rgb_resolution != depth_resolution:
            raise ValueError("RGB and depth sensors must have matching resolutions.")

        sim_config = habitat_sim.SimulatorConfiguration()
        sim_config.scene_id = str(self.scene_path)
        # The tested WSL/Mesa path uses the OpenGL renderer rather than CUDA EGL.
        sim_config.gpu_device_id = -1

        rgb_spec = habitat_sim.CameraSensorSpec()
        rgb_spec.uuid = "rgb"
        rgb_spec.sensor_type = habitat_sim.SensorType.COLOR
        rgb_spec.resolution = list(rgb_resolution)
        rgb_spec.hfov = hfov
        rgb_spec.position = [0.0, camera_height, 0.0]

        depth_spec = habitat_sim.CameraSensorSpec()
        depth_spec.uuid = "depth"
        depth_spec.sensor_type = habitat_sim.SensorType.DEPTH
        depth_spec.resolution = list(depth_resolution)
        depth_spec.hfov = hfov
        depth_spec.position = [0.0, camera_height, 0.0]

        agent_config = habitat_sim.AgentConfiguration()
        agent_config.sensor_specifications = [rgb_spec, depth_spec]

        self.camera_intrinsics = self._compute_camera_intrinsics(
            width=rgb_resolution[1],
            height=rgb_resolution[0],
            hfov_deg=hfov_deg,
        )

        try:
            self.sim = habitat_sim.Simulator(
                habitat_sim.Configuration(sim_config, [agent_config])
            )
            if not self.sim.pathfinder.is_loaded:
                raise RuntimeError(
                    f"Navigation mesh was not loaded for scene: {self.scene_path}"
                )
            self.agent = self.sim.get_agent(0)
        except Exception:
            self.close()
            raise

    def set_agent_pose(
        self,
        position: Any,
        yaw_radians: float = 0.0,
    ) -> None:
        """Place the agent at a navigable position with a chosen yaw."""
        if self.sim is None or self.agent is None:
            raise RuntimeError("Call start() before set_agent_pose().")

        state = habitat_sim.AgentState()
        state.position = np.asarray(position, dtype=np.float32)
        state.rotation = quaternion.from_rotation_vector(
            np.asarray([0.0, float(yaw_radians), 0.0], dtype=np.float64)
        )
        self.agent.set_state(state)

    def capture(self) -> dict[str, np.ndarray]:
        """Capture RGB, metric depth, intrinsics, and robot/camera world poses."""
        if self.sim is None or self.agent is None:
            raise RuntimeError("Call start() before capture().")
        if self.camera_intrinsics is None:
            raise RuntimeError("Camera intrinsics have not been initialized.")

        observations = self.sim.get_sensor_observations()
        state = self.agent.get_state()

        rgb = np.asarray(observations["rgb"])[..., :3].copy()
        depth = np.asarray(observations["depth"]).squeeze().astype(
            np.float32, copy=True
        )

        robot_position = np.asarray(state.position, dtype=np.float32).copy()
        robot_rotation = np.asarray(
            quaternion.as_rotation_matrix(state.rotation), dtype=np.float32
        )

        sensor_states = state.sensor_states
        if "rgb" not in sensor_states:
            raise RuntimeError("Habitat-Sim did not return the RGB sensor state.")
        camera_state = sensor_states["rgb"]

        robot_pose = self._pose_matrix(state.position, state.rotation)
        camera_pose = self._pose_matrix(
            camera_state.position, camera_state.rotation
        )

        return {
            "rgb": rgb,
            "depth": depth,
            "robot_position": robot_position,
            "robot_rotation": robot_rotation,
            "robot_pose": robot_pose,
            "camera_pose": camera_pose,
            "camera_intrinsics": self.camera_intrinsics.copy(),
        }

    def save_observation(
        self,
        observation: dict[str, np.ndarray],
        output_dir: str | Path,
        frame_index: int,
    ) -> None:
        """Save one synchronized RGB-D frame and its pose/calibration arrays."""
        output_dir = Path(output_dir)
        output_config = self.config.get("output", {})
        episode_config = self.config.get("episodes", {})
        frame_name = f"{frame_index:06d}"

        if bool(episode_config.get("save_rgb", True)):
            rgb_format = str(output_config.get("rgb_format", "png")).lower()
            if rgb_format != "png":
                raise ValueError("This collector currently supports RGB PNG only.")
            rgb_dir = output_dir / "rgb"
            rgb_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(observation["rgb"]).save(rgb_dir / f"{frame_name}.png")

        if bool(episode_config.get("save_depth", True)):
            depth_format = str(output_config.get("depth_format", "npy")).lower()
            if depth_format != "npy":
                raise ValueError("This collector currently supports depth NPY only.")
            depth_dir = output_dir / "depth"
            depth_dir.mkdir(parents=True, exist_ok=True)
            np.save(depth_dir / f"{frame_name}.npy", observation["depth"])

        pose_fields: dict[str, np.ndarray] = {}
        if bool(episode_config.get("save_robot_pose", True)):
            pose_fields["robot_position"] = observation["robot_position"]
            pose_fields["robot_rotation"] = observation["robot_rotation"]
            pose_fields["robot_pose"] = observation["robot_pose"]
        if bool(episode_config.get("save_camera_pose", True)):
            pose_fields["camera_pose"] = observation["camera_pose"]
        if bool(episode_config.get("save_camera_intrinsics", True)):
            pose_fields["camera_intrinsics"] = observation["camera_intrinsics"]

        if pose_fields:
            pose_dir = output_dir / "poses"
            pose_dir.mkdir(parents=True, exist_ok=True)
            np.savez(pose_dir / f"{frame_name}.npz", **pose_fields)

    def close(self) -> None:
        """Release Habitat-Sim resources."""
        if self.sim is not None:
            self.sim.close()
        self.sim = None
        self.agent = None

    def __enter__(self) -> "HabitatDataCollector":
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
