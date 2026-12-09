
"""Processed dataset loader for TinyStream-Nav."""

from pathlib import Path

import numpy as np
from PIL import Image


TARGET_HEIGHT = 336
TARGET_WIDTH = 448

SOURCE_HEIGHT = 480
SOURCE_WIDTH = 640


class TinyStreamDataset:
    """
    Loads processed RGB, depth, mask, geometry,
    camera intrinsics, and camera poses.

    Expected directory structure:

    data/
        raw/
            episodes/
                episode_000001/
                    poses/
                        000000.npz

        processed/
            rgb/episode_000001/000000.png
            depth/episode_000001/000000.npy
            masks/episode_000001/000000_mask.npy
            geometry/episode_000001/000000.npy

    Split filtering is supported through the dataset manifest.
    """

    VALID_SPLITS = {"train", "validation", "test"}

    def __init__(self, dataset_root, split=None):
        self.dataset_root = Path(dataset_root)

        self.processed_root = (
            self.dataset_root / "data" / "processed"
        )

        self.rgb_root = self.processed_root / "rgb"
        self.depth_root = self.processed_root / "depth"
        self.mask_root = self.processed_root / "masks"
        self.geometry_root = self.processed_root / "geometry"

        self.raw_episodes_root = (
            self.dataset_root / "data" / "raw" / "episodes"
        )

        self.split = split
        self.samples = []

        if split is not None and split not in self.VALID_SPLITS:
            raise ValueError(
                f"Invalid split '{split}'. "
                f"Choose from {sorted(self.VALID_SPLITS)}."
            )

        self._validate_directories()
        self._build_index()

    def _validate_directories(self):
        """Check that all required processed directories exist."""

        directories = [
            self.rgb_root,
            self.depth_root,
            self.mask_root,
            self.geometry_root,
            self.raw_episodes_root,
        ]

        for directory in directories:
            if not directory.is_dir():
                raise FileNotFoundError(
                    f"Required dataset directory not found: {directory}"
                )

    def _load_manifest(self):
        """Load the dataset manifest when split filtering is requested."""

        manifest_path = (
            self.dataset_root
            / "data"
            / "manifests"
            / "sample_manifest.json"
        )

        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Cannot filter by split. Manifest not found: "
                f"{manifest_path}"
            )

        import json

        try:
            with manifest_path.open("r", encoding="utf-8") as file:
                manifest = json.load(file)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Could not read dataset manifest: {manifest_path}"
            ) from exc

        if not isinstance(manifest, dict):
            raise ValueError("Dataset manifest must be a JSON object.")

        records = manifest.get("episodes")

        if not isinstance(records, list):
            raise ValueError(
                "Dataset manifest must contain an episodes list."
            )

        split_mapping = {}

        for record in records:
            if not isinstance(record, dict):
                raise ValueError("Invalid episode record in manifest.")

            episode_id = record.get("episode_id")
            episode_split = record.get("split")

            if not episode_id:
                raise ValueError(
                    "Manifest episode record is missing episode_id."
                )

            if episode_id in split_mapping:
                raise ValueError(
                    f"Duplicate episode in manifest: {episode_id}"
                )

            if (
                episode_split is not None
                and episode_split not in self.VALID_SPLITS
            ):
                raise ValueError(
                    f"Invalid split '{episode_split}' for {episode_id}."
                )

            split_mapping[episode_id] = episode_split

        return split_mapping

    def _validate_array(
        self, array, expected_shape, name, episode_id, frame_id
    ):
        """Validate array shape and numerical values."""

        if array.shape != expected_shape:
            raise ValueError(
                f"Unexpected {name} shape in "
                f"{episode_id}/{frame_id}: "
                f"{array.shape}, expected {expected_shape}"
            )

        if not np.issubdtype(array.dtype, np.number):
            raise ValueError(
                f"{name} must contain numeric values in "
                f"{episode_id}/{frame_id}."
            )

        if not np.isfinite(array).all():
            raise ValueError(
                f"{name} contains NaN or infinite values in "
                f"{episode_id}/{frame_id}."
            )

    def _load_camera_intrinsics(
        self, pose_path, episode_id, frame_id
    ):
        """
        Load original camera intrinsics and scale them
        to the processed image resolution.
        """

        if not pose_path.is_file():
            raise FileNotFoundError(
                f"Pose file not found: {pose_path}"
            )

        try:
            with np.load(pose_path, allow_pickle=False) as data:

                if "camera_intrinsics" not in data.files:
                    raise ValueError(
                        f"camera_intrinsics missing in "
                        f"{episode_id}/{frame_id}"
                    )

                intrinsics = data["camera_intrinsics"].astype(
                    np.float64
                )

        except (OSError, ValueError, EOFError) as exc:
            raise ValueError(
                f"Could not load camera intrinsics for "
                f"{episode_id}/{frame_id}"
            ) from exc

        if intrinsics.shape != (3, 3):
            raise ValueError(
                f"Invalid intrinsics shape in "
                f"{episode_id}/{frame_id}: {intrinsics.shape}"
            )

        if not np.isfinite(intrinsics).all():
            raise ValueError(
                f"Non-finite intrinsics in "
                f"{episode_id}/{frame_id}"
            )

        if intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0:
            raise ValueError(
                f"Invalid focal lengths in "
                f"{episode_id}/{frame_id}"
            )

        scale_x = TARGET_WIDTH / SOURCE_WIDTH
        scale_y = TARGET_HEIGHT / SOURCE_HEIGHT

        scale_matrix = np.diag([
            scale_x,
            scale_y,
            1.0,
        ])

        resized_intrinsics = scale_matrix @ intrinsics

        return resized_intrinsics.astype(np.float32)

    def _load_camera_pose(
        self, pose_path, episode_id, frame_id
    ):
        """
        Load the world-from-camera transformation matrix.

        The returned matrix transforms camera-coordinate
        points into Habitat world coordinates.
        """

        if not pose_path.is_file():
            raise FileNotFoundError(
                f"Pose file not found: {pose_path}"
            )

        try:
            with np.load(pose_path, allow_pickle=False) as data:

                if "camera_pose" not in data.files:
                    return None

                camera_pose = data["camera_pose"].astype(
                    np.float64
                )

        except (OSError, ValueError, EOFError) as exc:
            raise ValueError(
                f"Could not load camera pose for "
                f"{episode_id}/{frame_id}"
            ) from exc

        if camera_pose.shape != (4, 4):
            raise ValueError(
                f"Invalid camera pose shape in "
                f"{episode_id}/{frame_id}: {camera_pose.shape}"
            )

        if not np.isfinite(camera_pose).all():
            raise ValueError(
                f"Non-finite camera pose in "
                f"{episode_id}/{frame_id}"
            )

        expected_bottom_row = np.array(
            [0.0, 0.0, 0.0, 1.0],
            dtype=np.float64,
        )

        if not np.allclose(
            camera_pose[3],
            expected_bottom_row,
            atol=1e-5,
        ):
            raise ValueError(
                f"Invalid homogeneous camera pose matrix in "
                f"{episode_id}/{frame_id}"
            )

        rotation = camera_pose[:3, :3]

        if not np.allclose(
            rotation.T @ rotation,
            np.eye(3),
            atol=1e-4,
        ):
            raise ValueError(
                f"Camera rotation is not orthonormal in "
                f"{episode_id}/{frame_id}"
            )

        if not np.isclose(
            np.linalg.det(rotation),
            1.0,
            atol=1e-4,
        ):
            raise ValueError(
                f"Invalid camera rotation determinant in "
                f"{episode_id}/{frame_id}"
            )

        return camera_pose.astype(np.float32)

    def _build_index(self):
        """Find complete observations across all selected episodes."""

        episode_dirs = sorted(
            path for path in self.rgb_root.iterdir()
            if path.is_dir()
        )

        if not episode_dirs:
            raise RuntimeError("No processed episodes found.")

        split_mapping = None

        if self.split is not None:
            split_mapping = self._load_manifest()

            available_splits = {
                value for value in split_mapping.values()
                if value is not None
            }

            if self.split not in available_splits:
                raise ValueError(
                    f"No episodes are assigned to the '{self.split}' split. "
                    "Split assignments must be made in the manifest first."
                )

        dataset_episode_ids = {path.name for path in episode_dirs}

        if split_mapping is not None:
            unknown_manifest_ids = (
                set(split_mapping) - dataset_episode_ids
            )

            if unknown_manifest_ids:
                raise ValueError(
                    "Manifest references missing processed episodes: "
                    f"{sorted(unknown_manifest_ids)}"
                )

        for episode_dir in episode_dirs:
            episode_id = episode_dir.name

            if split_mapping is not None:
                if episode_id not in split_mapping:
                    raise ValueError(
                        f"Episode missing from manifest: {episode_id}"
                    )

                if split_mapping[episode_id] != self.split:
                    continue

            depth_dir = self.depth_root / episode_id
            mask_dir = self.mask_root / episode_id
            geometry_dir = self.geometry_root / episode_id

            pose_dir = (
                self.raw_episodes_root
                / episode_id
                / "poses"
            )

            modality_dirs = [
                depth_dir,
                mask_dir,
                geometry_dir,
                pose_dir,
            ]

            for directory in modality_dirs:
                if not directory.is_dir():
                    raise FileNotFoundError(
                        f"Missing required modality directory "
                        f"for {episode_id}: {directory}"
                    )

            rgb_files = sorted(episode_dir.glob("*.png"))

            if not rgb_files:
                raise RuntimeError(
                    f"No RGB frames found in {episode_id}."
                )

            rgb_stems = {path.stem for path in rgb_files}

            depth_stems = {
                path.stem for path in depth_dir.glob("*.npy")
            }

            mask_stems = {
                path.stem.removesuffix("_mask")
                for path in mask_dir.glob("*_mask.npy")
            }

            geometry_stems = {
                path.stem for path in geometry_dir.glob("*.npy")
            }

            pose_stems = {
                path.stem for path in pose_dir.glob("*.npz")
            }

            expected_stems = {
                "RGB": rgb_stems,
                "depth": depth_stems,
                "mask": mask_stems,
                "geometry": geometry_stems,
                "pose": pose_stems,
            }

            reference_stems = rgb_stems

            for modality, stems in expected_stems.items():
                if stems != reference_stems:
                    missing = sorted(reference_stems - stems)
                    extra = sorted(stems - reference_stems)

                    raise ValueError(
                        f"Frame mismatch in {episode_id}, {modality}. "
                        f"Missing: {missing}; extra: {extra}"
                    )

            for rgb_path in rgb_files:
                frame_id = rgb_path.stem

                sample = {
                    "episode_id": episode_id,
                    "frame_id": frame_id,
                    "rgb_path": rgb_path,
                    "depth_path": depth_dir / f"{frame_id}.npy",
                    "mask_path": mask_dir / f"{frame_id}_mask.npy",
                    "geometry_path": geometry_dir / f"{frame_id}.npy",
                    "pose_path": pose_dir / f"{frame_id}.npz",
                }

                self.samples.append(sample)

        if not self.samples:
            raise RuntimeError(
                "No processed observations found for the requested dataset."
            )

    def __len__(self):
        """Return the total number of observations."""
        return len(self.samples)

    def __getitem__(self, index):
        """Load and return one complete observation."""

        sample = self.samples[index]

        episode_id = sample["episode_id"]
        frame_id = sample["frame_id"]

        # Load RGB image.
        try:
            with Image.open(sample["rgb_path"]) as image:
                if image.size != (TARGET_WIDTH, TARGET_HEIGHT):
                    raise ValueError(
                        f"Unexpected RGB dimensions in "
                        f"{episode_id}/{frame_id}: {image.size}"
                    )

                rgb = np.asarray(
                    image.convert("RGB"),
                    dtype=np.uint8,
                ).copy()

        except (OSError, ValueError) as exc:
            raise ValueError(
                f"Could not load RGB image: "
                f"{episode_id}/{frame_id}"
            ) from exc

        # Load depth, mask, and geometry arrays.
        try:
            depth = np.load(
                sample["depth_path"],
                allow_pickle=False,
            )

            mask = np.load(
                sample["mask_path"],
                allow_pickle=False,
            )

            geometry = np.load(
                sample["geometry_path"],
                allow_pickle=False,
            )

        except (OSError, ValueError, EOFError) as exc:
            raise ValueError(
                f"Could not load processed arrays for "
                f"{episode_id}/{frame_id}"
            ) from exc

        # Validate array shapes and numerical values.
        expected_shape = (TARGET_HEIGHT, TARGET_WIDTH)

        self._validate_array(
            depth,
            expected_shape,
            "depth",
            episode_id,
            frame_id,
        )

        self._validate_array(
            mask,
            expected_shape,
            "mask",
            episode_id,
            frame_id,
        )

        self._validate_array(
            geometry,
            (TARGET_HEIGHT, TARGET_WIDTH, 3),
            "geometry",
            episode_id,
            frame_id,
        )

        if depth.dtype != np.float32:
            raise ValueError(
                f"Depth must be float32 in {episode_id}/{frame_id}."
            )

        if mask.dtype != np.uint8:
            raise ValueError(
                f"Mask must be uint8 in {episode_id}/{frame_id}."
            )

        if geometry.dtype != np.float32:
            raise ValueError(
                f"Geometry must be float32 in {episode_id}/{frame_id}."
            )

        if np.any(depth < 0):
            raise ValueError(
                f"Negative depth values in {episode_id}/{frame_id}."
            )

        if not np.isin(mask, [0, 255]).all():
            raise ValueError(
                f"Mask must contain only 0 and 255 in "
                f"{episode_id}/{frame_id}."
            )

        if np.any(depth[mask == 0] != 0):
            raise ValueError(
                f"Invalid depth pixels must be zero in "
                f"{episode_id}/{frame_id}."
            )

        if np.any(depth[mask == 255] <= 0):
            raise ValueError(
                f"Valid depth pixels must be positive in "
                f"{episode_id}/{frame_id}."
            )

        if np.any(geometry[mask == 0] != 0):
            raise ValueError(
                f"Invalid geometry pixels must be zero in "
                f"{episode_id}/{frame_id}."
            )

        # Load and resize camera intrinsics.
        camera_intrinsics = self._load_camera_intrinsics(
            sample["pose_path"],
            episode_id,
            frame_id,
        )

        # Load world-from-camera transformation.
        camera_pose = self._load_camera_pose(
            sample["pose_path"],
            episode_id,
            frame_id,
        )

        return {
            "rgb": rgb,
            "depth": depth,
            "mask": mask,
            "geometry": geometry,
            "camera_intrinsics": camera_intrinsics,
            "camera_pose": camera_pose,
            "episode_id": episode_id,
            "frame_id": frame_id,
        }
