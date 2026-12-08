
"""Temporal sequence dataset for TinyStream-Nav."""

import torch
from torch.utils.data import Dataset

from preprocessing.torch_dataset import TinyStreamTorchDataset


class TinyStreamTemporalDataset(Dataset):
    """
    Create past-frame sequences and their next-frame targets.

    Sequences are generated independently within each episode.
    No sequence can cross an episode boundary or a missing frame.
    """

    def __init__(
        self,
        dataset_root=".",
        sequence_length=3,
        stride=1,
        split=None,
    ):
        # Validate sequence parameters.
        if (
            not isinstance(sequence_length, int)
            or isinstance(sequence_length, bool)
        ):
            raise TypeError("Sequence length must be an integer.")

        if (
            not isinstance(stride, int)
            or isinstance(stride, bool)
        ):
            raise TypeError("Stride must be an integer.")

        if sequence_length <= 0:
            raise ValueError("Sequence length must be positive.")

        if stride <= 0:
            raise ValueError("Stride must be positive.")

        self.sequence_length = sequence_length
        self.stride = stride

        self.dataset = TinyStreamTorchDataset(
            dataset_root=dataset_root,
            split=split,
        )

        # Group observation indices by episode.
        episodes = {}

        for index, sample in enumerate(self.dataset.dataset.samples):
            episode_id = sample["episode_id"]
            frame_id = sample["frame_id"]

            try:
                numeric_frame_id = int(frame_id)
            except ValueError as exc:
                raise ValueError(
                    f"Frame ID must be numeric: "
                    f"{episode_id}/{frame_id}"
                ) from exc

            episodes.setdefault(episode_id, []).append(
                (numeric_frame_id, index)
            )

        self.windows = []

        # Generate temporal windows independently per episode.
        for episode_id, episode_frames in sorted(episodes.items()):

            episode_frames.sort(key=lambda item: item[0])

            frame_numbers = [
                item[0] for item in episode_frames
            ]

            indices = [
                item[1] for item in episode_frames
            ]

            # Ensure that no frames are missing.
            for i in range(1, len(frame_numbers)):
                if frame_numbers[i] != frame_numbers[i - 1] + 1:
                    raise ValueError(
                        f"Non-consecutive frames detected in "
                        f"{episode_id}: "
                        f"{frame_numbers[i - 1]} -> {frame_numbers[i]}"
                    )

            # Inputs contain sequence_length frames.
            # The following frame becomes the prediction target.
            window_size = sequence_length + 1

            for start in range(
                0,
                len(indices) - window_size + 1,
                stride,
            ):
                window_indices = indices[
                    start:start + window_size
                ]

                window_frame_ids = frame_numbers[
                    start:start + window_size
                ]

                self.windows.append({
                    "episode_id": episode_id,
                    "input_indices": window_indices[:-1],
                    "target_index": window_indices[-1],
                    "frame_ids": [
                        f"{frame_id:06d}"
                        for frame_id in window_frame_ids[:-1]
                    ],
                    "target_frame_id": (
                        f"{window_frame_ids[-1]:06d}"
                    ),
                })

        if not self.windows:
            raise RuntimeError(
                "No temporal windows could be generated. "
                "Check the episode lengths and sequence length."
            )

    def __len__(self):
        """Return the total number of temporal windows."""
        return len(self.windows)

    def __getitem__(self, index):
        """Load one temporal window and its next-frame target."""

        if not isinstance(index, int) or isinstance(index, bool):
            raise TypeError("Window index must be an integer.")

        if index < 0:
            index += len(self.windows)

        if index < 0 or index >= len(self.windows):
            raise IndexError(
                "Temporal dataset index out of range."
            )

        window = self.windows[index]

        # Load input observations.
        inputs = [
            self.dataset[i]
            for i in window["input_indices"]
        ]

        # Load the next-frame target.
        target = self.dataset[window["target_index"]]

        return {
            "rgb_sequence": torch.stack(
                [sample["rgb"] for sample in inputs]
            ),
            "depth_sequence": torch.stack(
                [sample["depth"] for sample in inputs]
            ),
            "mask_sequence": torch.stack(
                [sample["mask"] for sample in inputs]
            ),
            "geometry_sequence": torch.stack(
                [sample["geometry"] for sample in inputs]
            ),
            "camera_intrinsics_sequence": torch.stack(
                [sample["camera_intrinsics"] for sample in inputs]
            ),
            "target_rgb": target["rgb"],
            "target_depth": target["depth"],
            "target_mask": target["mask"],
            "target_geometry": target["geometry"],
            "target_camera_intrinsics": target["camera_intrinsics"],
            "episode_id": window["episode_id"],
            "frame_ids": window["frame_ids"],
            "target_frame_id": window["target_frame_id"],
        }
