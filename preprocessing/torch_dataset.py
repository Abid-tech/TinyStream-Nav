
"""PyTorch dataset wrapper for TinyStream-Nav."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from preprocessing.dataset import TinyStreamDataset
from preprocessing.image_processor import preprocess_rgb


class TinyStreamTorchDataset(Dataset):
    """
    Convert TinyStream observations into PyTorch tensors.

    Tensor formats:
        RGB:               (3, 336, 448), float32, [0, 1]
        Depth:             (1, 336, 448), float32
        Mask:              (1, 336, 448), bool
        Depth 64:          (1, 64, 64), float32
        Depth mask 64:     (1, 64, 64), bool
        Geometry:          (3, 336, 448), float32
        Camera intrinsics: (3, 3), float32
        Camera pose:       (4, 4), float32
    """

    def __init__(
        self,
        dataset_root=".",
        indices=None,
        split=None,
    ):
        self.dataset_root = Path(dataset_root)

        self.dataset = TinyStreamDataset(
            dataset_root=dataset_root,
            split=split,
        )

        if indices is None:
            self.indices = list(range(len(self.dataset)))

        else:
            self.indices = list(indices)

            if not all(
                isinstance(index, (int, np.integer))
                and not isinstance(index, (bool, np.bool_))
                for index in self.indices
            ):
                raise TypeError(
                    "All dataset indices must be integers."
                )

            if any(
                index < 0 or index >= len(self.dataset)
                for index in self.indices
            ):
                raise IndexError("Dataset index out of range.")

        if not self.indices:
            raise ValueError(
                "The PyTorch dataset contains no samples."
            )

    def __len__(self):
        """Return the number of selected observations."""
        return len(self.indices)

    def __getitem__(self, index):
        """Load one observation and convert it into tensors."""

        if not isinstance(index, (int, np.integer)):
            raise TypeError("Index must be an integer.")

        if index < 0:
            index += len(self.indices)

        if index < 0 or index >= len(self.indices):
            raise IndexError("PyTorch dataset index out of range.")

        sample = self.dataset[self.indices[index]]

        episode_id = sample["episode_id"]
        frame_id = sample["frame_id"]

        # RGB: HWC uint8 -> CHW float32 [0, 1].
        rgb = preprocess_rgb(sample["rgb"])

        # Existing 448x336 depth and mask.
        depth = sample["depth"][None, :, :].copy()
        mask = (sample["mask"] == 255)[None, :, :].copy()

        # Load optional 64x64 depth and mask.
        # Older fixtures/datasets may not contain these files yet.
        depth_64_path = (
            self.dataset_root
            / "data"
            / "processed"
            / "depth_64"
            / episode_id
            / f"{frame_id}.npy"
        )

        mask_64_path = (
            self.dataset_root
            / "data"
            / "processed"
            / "depth_masks_64"
            / episode_id
            / f"{frame_id}_mask.npy"
        )

        depth_64_exists = depth_64_path.is_file()
        mask_64_exists = mask_64_path.is_file()

        if depth_64_exists != mask_64_exists:
            raise FileNotFoundError(
                "64x64 depth and mask must either both exist or both be absent. "
                f"Depth: {depth_64_path}; mask: {mask_64_path}"
            )

        if depth_64_exists:
            depth_64 = np.load(
                depth_64_path, allow_pickle=False
            ).astype(np.float32, copy=False)

            mask_64_raw = np.load(
                mask_64_path, allow_pickle=False
            )

            if depth_64.shape != (64, 64):
                raise ValueError(
                    f"Expected 64x64 depth, got {depth_64.shape}: "
                    f"{depth_64_path}"
                )

            if mask_64_raw.shape != (64, 64):
                raise ValueError(
                    f"Expected 64x64 mask, got {mask_64_raw.shape}: "
                    f"{mask_64_path}"
                )

            if not np.isfinite(depth_64).all():
                raise ValueError(
                    f"Non-finite values in 64x64 depth: {depth_64_path}"
                )

            if not np.isin(mask_64_raw, [0, 255]).all():
                raise ValueError(
                    f"64x64 mask must contain only 0 and 255: "
                    f"{mask_64_path}"
                )

            if np.any(depth_64[mask_64_raw == 0] != 0):
                raise ValueError(
                    f"Invalid 64x64 depth pixels must be zero: "
                    f"{depth_64_path}"
                )

            if np.any(depth_64[mask_64_raw == 255] <= 0):
                raise ValueError(
                    f"Valid 64x64 depth pixels must be positive: "
                    f"{depth_64_path}"
                )

            depth_64 = depth_64[None, :, :].copy()
            mask_64 = (mask_64_raw == 255)[None, :, :].copy()
        else:
            depth_64 = None
            mask_64 = None

        # Geometry: HWC -> CHW.
        geometry = np.transpose(
            sample["geometry"], (2, 0, 1)
        ).copy()

        # Camera intrinsics and world-from-camera pose.
        camera_intrinsics = sample["camera_intrinsics"].copy()
        camera_pose = sample["camera_pose"]

        if camera_pose is not None:
            camera_pose = camera_pose.copy()

        return {
            "rgb": torch.from_numpy(rgb),
            "depth": torch.from_numpy(depth),
            "mask": torch.from_numpy(mask),
            "depth_64": (
                torch.from_numpy(depth_64)
                if depth_64 is not None
                else None
            ),
            "depth_mask_64": (
                torch.from_numpy(mask_64)
                if mask_64 is not None
                else None
            ),
            "geometry": torch.from_numpy(geometry),
            "camera_intrinsics": torch.from_numpy(camera_intrinsics),
            "camera_pose": (
                torch.from_numpy(camera_pose)
                if camera_pose is not None
                else None
            ),
            "episode_id": episode_id,
            "frame_id": frame_id,
        }
