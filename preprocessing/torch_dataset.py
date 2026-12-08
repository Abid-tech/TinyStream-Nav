
"""PyTorch dataset wrapper for TinyStream-Nav."""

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
        Geometry:          (3, 336, 448), float32
        Camera intrinsics: (3, 3), float32
    """

    def __init__(
        self,
        dataset_root=".",
        indices=None,
        split=None,
    ):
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

        # RGB: shared preprocessing, HWC uint8 -> CHW float32 [0, 1].
        rgb = preprocess_rgb(sample["rgb"])

        # Depth: HW -> 1HW.
        depth = sample["depth"][None, :, :].copy()

        # Mask: HW -> 1HW, convert to boolean.
        mask = (sample["mask"] == 255)[None, :, :].copy()

        # Geometry: HWC -> CHW.
        geometry = np.transpose(
            sample["geometry"], (2, 0, 1)
        ).copy()

        # Camera intrinsics: 3x3 matrix.
        camera_intrinsics = sample["camera_intrinsics"].copy()

        return {
            "rgb": torch.from_numpy(rgb),
            "depth": torch.from_numpy(depth),
            "mask": torch.from_numpy(mask),
            "geometry": torch.from_numpy(geometry),
            "camera_intrinsics": torch.from_numpy(camera_intrinsics),
            "episode_id": sample["episode_id"],
            "frame_id": sample["frame_id"],
        }
