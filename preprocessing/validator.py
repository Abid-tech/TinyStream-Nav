
"""Validation utilities for the TinyStream-Nav raw dataset."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image


def _resolve_path(project_root, configured_path):
    """Resolve a configured path relative to the project root."""
    path = Path(configured_path)
    return path if path.is_absolute() else project_root / path


def _check_array(array, expected_shape, name, path, errors):
    """Check an array's shape and numerical validity."""
    if array.shape != expected_shape:
        errors.append(
            f"{name} has shape {array.shape}; expected {expected_shape}: {path}"
        )
        return False

    if not np.issubdtype(array.dtype, np.number):
        errors.append(f"{name} is not numeric: {path}")
        return False

    if not np.isfinite(array).all():
        errors.append(f"{name} contains non-finite values: {path}")
        return False

    return True


def _check_rotation(rotation, name, path, errors, atol=1e-4):
    """Check that a rotation matrix is orthonormal with determinant +1."""
    if not _check_array(rotation, (3, 3), name, path, errors):
        return

    if not np.allclose(
        rotation.T @ rotation,
        np.eye(3),
        atol=atol,
    ):
        errors.append(f"{name} is not orthonormal: {path}")

    determinant = np.linalg.det(rotation)

    if not np.isclose(determinant, 1.0, atol=atol):
        errors.append(
            f"{name} determinant is {determinant}; expected +1: {path}"
        )


def _check_pose(pose, name, path, errors):
    """Validate a 4x4 homogeneous transformation matrix."""
    if not _check_array(pose, (4, 4), name, path, errors):
        return

    if not np.allclose(
        pose[3],
        [0.0, 0.0, 0.0, 1.0],
        atol=1e-5,
    ):
        errors.append(f"{name} has an invalid homogeneous bottom row: {path}")

    _check_rotation(pose[:3, :3], f"{name} rotation", path, errors)


def _expected_intrinsics(sensor_config):
    """Calculate expected intrinsics using the collector's pinhole model."""
    width = int(sensor_config["width"])
    height = int(sensor_config["height"])
    hfov = float(sensor_config["hfov"])

    if width <= 0 or height <= 0:
        raise ValueError("Sensor dimensions must be positive.")

    if not np.isfinite(hfov) or not 0.0 < hfov < 180.0:
        raise ValueError("Horizontal FOV must be between 0 and 180 degrees.")

    fx = (width / 2.0) / np.tan(np.deg2rad(hfov) / 2.0)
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


def validate_dataset(dataset_root, config_path=None):
    """Validate a TinyStream-Nav raw dataset using collector.yaml."""

    project_root = Path(dataset_root).resolve()

    if config_path is None:
        config_path = project_root / "configs" / "collector.yaml"
    else:
        config_path = Path(config_path)
        if not config_path.is_absolute():
            config_path = project_root / config_path

    errors = []
    warnings = []

    if not config_path.is_file():
        return {
            "valid": False,
            "errors": [f"Configuration file not found: {config_path}"],
            "warnings": [],
            "episode_count": 0,
            "rgb_count": 0,
            "depth_count": 0,
            "pose_count": 0,
            "action_count": 0,
        }

    try:
        with config_path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file) or {}
    except (OSError, yaml.YAMLError) as exc:
        return {
            "valid": False,
            "errors": [f"Could not read configuration: {exc}"],
            "warnings": [],
            "episode_count": 0,
            "rgb_count": 0,
            "depth_count": 0,
            "pose_count": 0,
            "action_count": 0,
        }

    collector = config.get("collector", {})
    if not isinstance(collector, dict):
        return {
            "valid": False,
            "errors": ["Configuration must contain a collector mapping."],
            "warnings": [],
            "episode_count": 0,
            "rgb_count": 0,
            "depth_count": 0,
            "pose_count": 0,
            "action_count": 0,
        }

    output_config = collector.get("output", {})
    sensor_config = collector.get("sensors", {})
    episode_config = collector.get("episodes", {})
    manifest_config = collector.get("manifest", {})

    episodes_dir = _resolve_path(
        project_root,
        output_config.get("root_dir", "data/raw/episodes"),
    )

    manifest_dir = _resolve_path(
        project_root,
        manifest_config.get("directory", "data/manifests"),
    )

    manifest_path = manifest_dir / manifest_config.get(
        "filename", "sample_manifest.json"
    )

    rgb_config = sensor_config.get("rgb", {})
    depth_config = sensor_config.get("depth", {})

    expected_width = int(rgb_config.get("width", 640))
    expected_height = int(rgb_config.get("height", 480))
    expected_rgb_channels = int(rgb_config.get("channels", 3))

    expected_depth_shape = (
        int(depth_config.get("height", expected_height)),
        int(depth_config.get("width", expected_width)),
    )

    save_rgb = episode_config.get("save_rgb", True)
    save_depth = episode_config.get("save_depth", True)
    save_robot_pose = episode_config.get("save_robot_pose", True)
    save_camera_pose = episode_config.get("save_camera_pose", True)
    save_camera_intrinsics = episode_config.get(
        "save_camera_intrinsics", True
    )
    save_actions = episode_config.get("save_expert_actions", True)
    save_metadata = episode_config.get("save_episode_metadata", True)

    if not episodes_dir.is_dir():
        return {
            "valid": False,
            "errors": [f"Episodes directory not found: {episodes_dir}"],
            "warnings": [],
            "episode_count": 0,
            "rgb_count": 0,
            "depth_count": 0,
            "pose_count": 0,
            "action_count": 0,
        }

    # Calculate the expected camera intrinsics.
    expected_intrinsics = None

    if save_camera_intrinsics:
        try:
            intrinsics_config = {
                "width": expected_width,
                "height": expected_height,
                "hfov": sensor_config["hfov"],
            }
            expected_intrinsics = _expected_intrinsics(intrinsics_config)
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"Cannot calculate expected intrinsics: {exc}")

    # The sample manifest is required by the Part C pipeline.
    manifest = {}

    if not manifest_path.is_file():
        errors.append(f"Required manifest not found: {manifest_path}")
    else:
        try:
            with manifest_path.open("r", encoding="utf-8") as file:
                manifest = json.load(file)

            if not isinstance(manifest, dict):
                errors.append("Manifest must contain a JSON object.")
                manifest = {}

        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"Could not read manifest: {exc}")

    episodes = sorted(
        path for path in episodes_dir.iterdir()
        if path.is_dir() and path.name.startswith("episode_")
    )

    rgb_count = 0
    depth_count = 0
    pose_count = 0
    action_count = 0

    manifest_records = manifest.get("episodes", [])

    if not isinstance(manifest_records, list):
        errors.append("Manifest episodes field must be a list.")
        manifest_records = []

    manifest_episodes = {}

    for item in manifest_records:
        if not isinstance(item, dict) or not item.get("episode_id"):
            errors.append("Invalid episode record in manifest.")
            continue

        episode_id = item["episode_id"]

        if episode_id in manifest_episodes:
            errors.append(f"Duplicate manifest episode: {episode_id}")
        else:
            manifest_episodes[episode_id] = item

    required_pose_fields = set()

    if save_robot_pose:
        required_pose_fields.update(
            {"robot_position", "robot_rotation", "robot_pose"}
        )

    if save_camera_pose:
        required_pose_fields.add("camera_pose")

    if save_camera_intrinsics:
        required_pose_fields.add("camera_intrinsics")

    expected_pose_shapes = {
        "robot_position": (3,),
        "robot_rotation": (3, 3),
        "robot_pose": (4, 4),
        "camera_pose": (4, 4),
        "camera_intrinsics": (3, 3),
    }

    for episode_dir in episodes:
        episode_id = episode_dir.name

        rgb_dir = episode_dir / "rgb"
        depth_dir = episode_dir / "depth"
        pose_dir = episode_dir / "poses"

        rgb_files = (
            sorted(rgb_dir.glob("*.png")) if rgb_dir.is_dir() else []
        )
        depth_files = (
            sorted(depth_dir.glob("*.npy")) if depth_dir.is_dir() else []
        )
        pose_files = (
            sorted(pose_dir.glob("*.npz")) if pose_dir.is_dir() else []
        )

        # RGB validation
        if save_rgb:
            if not rgb_dir.is_dir():
                errors.append(f"Missing RGB directory: {rgb_dir}")

            if not rgb_files:
                errors.append(f"No RGB frames in {episode_id}")

            rgb_count += len(rgb_files)

            for image_path in rgb_files:
                try:
                    with Image.open(image_path) as image:
                        if image.mode != "RGB":
                            errors.append(
                                f"RGB image has mode {image.mode}: {image_path}"
                            )

                        if image.size != (expected_width, expected_height):
                            errors.append(
                                f"RGB image has size {image.size}; expected "
                                f"{(expected_width, expected_height)}: {image_path}"
                            )

                        if len(image.getbands()) != expected_rgb_channels:
                            errors.append(
                                f"Unexpected RGB channel count: {image_path}"
                            )

                except Exception as exc:
                    errors.append(
                        f"Cannot read image {image_path}: {exc}"
                    )

        # Depth validation
        if save_depth:
            if not depth_dir.is_dir():
                errors.append(f"Missing depth directory: {depth_dir}")

            if not depth_files:
                errors.append(f"No depth frames in {episode_id}")

            depth_count += len(depth_files)

            for depth_path in depth_files:
                try:
                    depth = np.load(depth_path, allow_pickle=False)

                    if depth.shape != expected_depth_shape:
                        errors.append(
                            f"Depth has shape {depth.shape}; expected "
                            f"{expected_depth_shape}: {depth_path}"
                        )

                    if depth.dtype != np.float32:
                        errors.append(
                            f"Depth must be float32, got {depth.dtype}: "
                            f"{depth_path}"
                        )

                    if not np.isfinite(depth).all():
                        errors.append(
                            f"Depth contains non-finite values: {depth_path}"
                        )

                    if np.any(depth < 0):
                        errors.append(
                            f"Depth contains negative values: {depth_path}"
                        )

                except Exception as exc:
                    errors.append(
                        f"Cannot load depth {depth_path}: {exc}"
                    )

        # Pose validation
        if required_pose_fields:
            if not pose_dir.is_dir():
                errors.append(f"Missing pose directory: {pose_dir}")

            if not pose_files:
                errors.append(f"No pose files in {episode_id}")

            pose_count += len(pose_files)

            for pose_path in pose_files:
                try:
                    with np.load(pose_path, allow_pickle=False) as pose:
                        missing = required_pose_fields.difference(pose.files)

                        if missing:
                            errors.append(
                                f"Missing pose fields in {pose_path}: "
                                f"{sorted(missing)}"
                            )

                        for field in required_pose_fields.intersection(pose.files):
                            array = pose[field]

                            if not _check_array(
                                array,
                                expected_pose_shapes[field],
                                field,
                                pose_path,
                                errors,
                            ):
                                continue

                            if field == "robot_rotation":
                                _check_rotation(
                                    array, field, pose_path, errors
                                )

                            elif field in ("robot_pose", "camera_pose"):
                                _check_pose(
                                    array, field, pose_path, errors
                                )

                            elif field == "camera_intrinsics":
                                if expected_intrinsics is not None and not np.allclose(
                                    array,
                                    expected_intrinsics,
                                    rtol=1e-4,
                                    atol=1e-3,
                                ):
                                    errors.append(
                                        "Camera intrinsics do not match "
                                        f"collector configuration: {pose_path}"
                                    )

                except Exception as exc:
                    errors.append(
                        f"Cannot load pose {pose_path}: {exc}"
                    )

        # Frame filename alignment
        frame_sets = []

        if save_rgb:
            frame_sets.append(
                ("RGB", {path.stem for path in rgb_files})
            )

        if save_depth:
            frame_sets.append(
                ("depth", {path.stem for path in depth_files})
            )

        if required_pose_fields:
            frame_sets.append(
                ("pose", {path.stem for path in pose_files})
            )

        if frame_sets:
            reference_name, reference_frames = frame_sets[0]

            for modality_name, modality_frames in frame_sets[1:]:
                if modality_frames != reference_frames:
                    errors.append(
                        f"Frame filename mismatch in {episode_id}: "
                        f"{reference_name}={len(reference_frames)}, "
                        f"{modality_name}={len(modality_frames)}"
                    )

        # Actions validation
        actions_path = episode_dir / "actions.json"
        episode_action_count = None

        if save_actions:
            if not actions_path.is_file():
                errors.append(f"Missing actions file: {actions_path}")
            else:
                try:
                    with actions_path.open("r", encoding="utf-8") as file:
                        actions_data = json.load(file)

                    if not isinstance(actions_data, dict):
                        errors.append(
                            f"Actions file must contain a JSON object: {actions_path}"
                        )
                    else:
                        actions = actions_data.get("actions")

                        if not isinstance(actions, list):
                            errors.append(
                                f"Actions must be a list: {actions_path}"
                            )
                        else:
                            episode_action_count = len(actions)
                            action_count += episode_action_count

                            for index, action in enumerate(actions):
                                if not isinstance(action, dict):
                                    errors.append(
                                        f"Invalid action record {index}: {actions_path}"
                                    )
                                    continue

                                if action.get("index") != index:
                                    errors.append(
                                        f"Incorrect action index {index}: {actions_path}"
                                    )

                                if action.get("source_frame") != index:
                                    errors.append(
                                        f"Incorrect source_frame at action "
                                        f"{index}: {actions_path}"
                                    )

                                if action.get("target_frame") != index + 1:
                                    errors.append(
                                        f"Incorrect target_frame at action "
                                        f"{index}: {actions_path}"
                                    )

                            executed_count = actions_data.get(
                                "executed_action_count"
                            )

                            if (
                                executed_count is not None
                                and executed_count != episode_action_count
                            ):
                                errors.append(
                                    f"Action count mismatch in {actions_path}"
                                )

                except Exception as exc:
                    errors.append(
                        f"Cannot read actions file {actions_path}: {exc}"
                    )

        # Episode metadata validation
        metadata_path = episode_dir / "metadata.json"

        if save_metadata:
            if not metadata_path.is_file():
                errors.append(f"Missing metadata file: {metadata_path}")
            else:
                try:
                    with metadata_path.open("r", encoding="utf-8") as file:
                        metadata = json.load(file)

                    if not isinstance(metadata, dict):
                        errors.append(
                            f"Metadata must be a JSON object: {metadata_path}"
                        )
                    else:
                        if metadata.get("episode_id") != episode_id:
                            errors.append(
                                f"Episode ID mismatch in {metadata_path}"
                            )

                        metadata_frame_count = metadata.get("frame_count")

                        if (
                            save_rgb
                            and metadata_frame_count is not None
                            and metadata_frame_count != len(rgb_files)
                        ):
                            errors.append(
                                f"Metadata frame count mismatch: {metadata_path}"
                            )

                        metadata_action_count = metadata.get("action_count")

                        if (
                            metadata_action_count is not None
                            and episode_action_count is not None
                            and metadata_action_count != episode_action_count
                        ):
                            errors.append(
                                f"Metadata action count mismatch: {metadata_path}"
                            )

                except Exception as exc:
                    errors.append(
                        f"Cannot read metadata file {metadata_path}: {exc}"
                    )

        # Manifest validation
        manifest_record = manifest_episodes.get(episode_id)

        if manifest and manifest_record is None:
            errors.append(
                f"Episode missing from manifest: {episode_id}"
            )

        elif manifest_record is not None:
            manifest_frame_count = manifest_record.get("frame_count")

            if (
                save_rgb
                and manifest_frame_count is not None
                and manifest_frame_count != len(rgb_files)
            ):
                errors.append(
                    f"Manifest frame count mismatch: {episode_id}"
                )

            manifest_action_count = manifest_record.get("action_count")

            if (
                save_actions
                and manifest_action_count is not None
                and episode_action_count is not None
                and manifest_action_count != episode_action_count
            ):
                errors.append(
                    f"Manifest action count mismatch: {episode_id}"
                )

    # Dataset-level checks
    if not episodes:
        errors.append("No episode directories found.")

    if manifest:
        manifest_ids = set(manifest_episodes)
        dataset_ids = {episode.name for episode in episodes}

        for missing_id in sorted(manifest_ids - dataset_ids):
            errors.append(
                f"Manifest episode directory not found: {missing_id}"
            )

        manifest_episode_count = manifest.get("episode_count")

        if (
            manifest_episode_count is not None
            and manifest_episode_count != len(manifest_episodes)
        ):
            errors.append(
                "Manifest episode_count does not match its records."
            )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "episode_count": len(episodes),
        "rgb_count": rgb_count,
        "depth_count": depth_count,
        "pose_count": pose_count,
        "action_count": action_count,
    }


def print_validation_report(result):
    """Print a readable dataset validation report."""

    print("\n===== TinyStream-Nav Dataset Validation =====")
    print(f"Valid: {result['valid']}")
    print(f"Episodes: {result['episode_count']}")
    print(f"RGB frames: {result['rgb_count']}")
    print(f"Depth frames: {result['depth_count']}")
    print(f"Pose files: {result['pose_count']}")
    print(f"Action transitions: {result['action_count']}")

    print(f"\nErrors: {len(result['errors'])}")
    for error in result["errors"]:
        print(f"ERROR: {error}")

    print(f"\nWarnings: {len(result['warnings'])}")
    for warning in result["warnings"]:
        print(f"WARNING: {warning}")

    print("=============================================\n")


def save_validation_report(result, output_path):
    """Save the validation result as JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Validate the TinyStream-Nav raw dataset."
    )

    parser.add_argument(
        "--root",
        default=".",
        help="Project root directory (default: current directory).",
    )

    parser.add_argument(
        "--config",
        default=None,
        help="Optional collector YAML configuration path.",
    )

    parser.add_argument(
        "--report",
        default="outputs/metrics/part_c_validation_report.json",
        help="Path for the JSON validation report.",
    )

    args = parser.parse_args()

    result = validate_dataset(args.root, args.config)
    print_validation_report(result)

    report_path = Path(args.root).resolve() / args.report
    save_validation_report(result, report_path)

    print(f"JSON report saved to: {report_path}")

    raise SystemExit(0 if result["valid"] else 1)
