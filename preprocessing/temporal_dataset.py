
"""Temporal sequence dataset with ground-truth relative pose labels."""

import numpy as np
import torch
from torch.utils.data import Dataset

from preprocessing.torch_dataset import TinyStreamTorchDataset
from preprocessing.teacher_cache import VGGTTeacherCache


def temporal_collate_fn(batch):
    """
    Collate temporal samples while preserving optional fields.

    Tensor fields are stacked. Optional tensor fields remain None when
    every sample is None; mixed None/tensor values raise an error.
    Metadata fields remain Python lists.
    """
    if not batch:
        raise ValueError("Cannot collate an empty batch.")

    collated = {}
    keys = batch[0].keys()

    for key in keys:
        values = [sample[key] for sample in batch]

        if all(value is None for value in values):
            collated[key] = None
        elif any(value is None for value in values):
            raise ValueError(
                f"Mixed missing and present values in batch field '{key}'. "
                "Ensure optional modalities are consistently available."
            )
        elif all(torch.is_tensor(value) for value in values):
            collated[key] = torch.stack(values, dim=0)
        else:
            collated[key] = values

    return collated


def compute_relative_pose(source_pose, target_pose, epsilon=1e-6):
    """Compute relative camera motion from source to target."""

    source_pose = np.asarray(source_pose, dtype=np.float32)
    target_pose = np.asarray(target_pose, dtype=np.float32)

    if source_pose.shape != (4, 4) or target_pose.shape != (4, 4):
        raise ValueError("Camera poses must have shape (4, 4).")

    if not np.isfinite(source_pose).all() or not np.isfinite(target_pose).all():
        raise ValueError("Camera poses contain NaN or infinity.")

    source_rotation = source_pose[:3, :3]
    target_rotation = target_pose[:3, :3]

    source_position = source_pose[:3, 3]
    target_position = target_pose[:3, 3]

    relative_rotation = source_rotation.T @ target_rotation

    relative_translation = (
        source_rotation.T @ (target_position - source_position)
    )

    translation_magnitude = np.linalg.norm(relative_translation)

    if translation_magnitude > epsilon:
        translation_direction = (
            relative_translation / translation_magnitude
        ).astype(np.float32)
        direction_mask = 1.0
    else:
        translation_direction = np.zeros(3, dtype=np.float32)
        direction_mask = 0.0

    return {
        "relative_rotation": torch.from_numpy(
            relative_rotation.astype(np.float32)
        ),
        "translation_direction": torch.from_numpy(
            translation_direction
        ),
        "translation_magnitude": torch.tensor(
            translation_magnitude, dtype=torch.float32
        ),
        "pose_mask": torch.tensor(1.0, dtype=torch.float32),
        "direction_mask": torch.tensor(
            direction_mask, dtype=torch.float32
        ),
    }


class TinyStreamTemporalDataset(Dataset):
    """Create past-frame sequences and their next-frame targets."""

    def __init__(
        self,
        dataset_root=".",
        sequence_length=3,
        stride=1,
        split=None,
        teacher_cache_dir=None,
        enable_teacher_pose_supervision=False,
    ):
        if (
            not isinstance(sequence_length, int)
            or isinstance(sequence_length, bool)
        ):
            raise TypeError("Sequence length must be an integer.")

        if not isinstance(stride, int) or isinstance(stride, bool):
            raise TypeError("Stride must be an integer.")

        if sequence_length <= 0:
            raise ValueError("Sequence length must be positive.")

        if stride <= 0:
            raise ValueError("Stride must be positive.")

        self.sequence_length = sequence_length

        self.teacher_cache = None
        if teacher_cache_dir is not None:
            self.teacher_cache = VGGTTeacherCache(
                teacher_cache_dir,
                expected_window=8,
                enable_pose_supervision=enable_teacher_pose_supervision,
            )

        self.dataset = TinyStreamTorchDataset(
            dataset_root=dataset_root,
            split=split,
        )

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

        for episode_id, episode_frames in sorted(episodes.items()):
            episode_frames.sort(key=lambda item: item[0])

            frame_numbers = [item[0] for item in episode_frames]
            indices = [item[1] for item in episode_frames]

            for i in range(1, len(frame_numbers)):
                if frame_numbers[i] != frame_numbers[i - 1] + 1:
                    raise ValueError(
                        f"Non-consecutive frames detected in "
                        f"{episode_id}: "
                        f"{frame_numbers[i - 1]} -> {frame_numbers[i]}"
                    )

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
                "Check episode lengths and sequence length."
            )

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        if not isinstance(index, int) or isinstance(index, bool):
            raise TypeError("Window index must be an integer.")

        if index < 0:
            index += len(self.windows)

        if index < 0 or index >= len(self.windows):
            raise IndexError("Temporal dataset index out of range.")

        window = self.windows[index]

        inputs = [
            self.dataset[i]
            for i in window["input_indices"]
        ]

        target = self.dataset[window["target_index"]]

        # Generate pose labels only when the required poses exist.
        if (
            inputs[-1]["camera_pose"] is not None
            and target["camera_pose"] is not None
        ):
            pose_labels = compute_relative_pose(
                inputs[-1]["camera_pose"],
                target["camera_pose"],
            )
        else:
            pose_labels = {
                "relative_rotation": torch.zeros(
                    (3, 3), dtype=torch.float32
                ),
                "translation_direction": torch.zeros(
                    3, dtype=torch.float32
                ),
                "translation_magnitude": torch.tensor(0.0),
                "pose_mask": torch.tensor(0.0),
                "direction_mask": torch.tensor(0.0),
            }

        # Optional 64x64 inputs must be consistently present within a window.
        depth64_presence = [
            sample["depth_64"] is not None for sample in inputs
        ]
        mask64_presence = [
            sample["depth_mask_64"] is not None for sample in inputs
        ]

        if any(depth64_presence) and not all(depth64_presence):
            raise ValueError(
                f"Incomplete 64x64 depth sequence in {window['episode_id']}."
            )

        if any(mask64_presence) and not all(mask64_presence):
            raise ValueError(
                f"Incomplete 64x64 depth-mask sequence in {window['episode_id']}."
            )

        if (target["depth_64"] is None) != (target["depth_mask_64"] is None):
            raise ValueError(
                f"Target 64x64 depth/mask mismatch in {window['episode_id']}."
            )

        # VGGT cache labels are indexed by target frame t and represent
        # the pair (t-1, t). They are kept distinct from Habitat labels.
        teacher_labels = {}
        if self.teacher_cache is not None:
            teacher = self.teacher_cache.get_frame(
                window["episode_id"], window["target_frame_id"]
            )
            teacher_labels = {
                "teacher_depth": torch.from_numpy(teacher["teacher_depth"][None]),
                "teacher_depth_conf": torch.from_numpy(teacher["teacher_depth_conf"][None]),
                "teacher_intrinsics": torch.from_numpy(teacher["teacher_intrinsics"]),
                "teacher_relative_rotation": torch.from_numpy(teacher["teacher_rel_rotation"]),
                "teacher_translation_direction": torch.from_numpy(teacher["teacher_rel_direction"]),
                "teacher_relative_translation": torch.from_numpy(teacher["teacher_rel_translation"]),
                "teacher_pair_valid": torch.tensor(teacher["teacher_pair_valid"]),
                "teacher_pose_supervision_valid": torch.tensor(
                    teacher["teacher_pose_supervision_valid"]
                ),
                "teacher_window_start": torch.tensor(
                    teacher["teacher_window_start"], dtype=torch.int64
                ),
                "teacher_frame_index": torch.tensor(
                    teacher["teacher_frame_index"], dtype=torch.int64
                ),
            }

        return {
            **teacher_labels,
            # Existing input sequences.
            "rgb_sequence": torch.stack(
                [sample["rgb"] for sample in inputs]
            ),
            "depth_sequence": torch.stack(
                [sample["depth"] for sample in inputs]
            ),
            "mask_sequence": torch.stack(
                [sample["mask"] for sample in inputs]
            ),

            # New 64x64 input sequences.
            "depth_64_sequence": (
                torch.stack([sample["depth_64"] for sample in inputs])
                if all(sample["depth_64"] is not None for sample in inputs)
                else None
            ),
            "depth_mask_64_sequence": (
                torch.stack(
                    [sample["depth_mask_64"] for sample in inputs]
                )
                if all(
                    sample["depth_mask_64"] is not None
                    for sample in inputs
                )
                else None
            ),

            "geometry_sequence": torch.stack(
                [sample["geometry"] for sample in inputs]
            ),
            "camera_intrinsics_sequence": torch.stack(
                [sample["camera_intrinsics"] for sample in inputs]
            ),
            "camera_pose_sequence": (
                torch.stack(
                    [sample["camera_pose"] for sample in inputs]
                )
                if all(
                    sample["camera_pose"] is not None
                    for sample in inputs
                )
                else None
            ),

            # Existing target fields.
            "target_rgb": target["rgb"],
            "target_depth": target["depth"],
            "target_mask": target["mask"],

            # New 64x64 target fields.
            "target_depth_64": target["depth_64"],
            "target_depth_mask_64": target["depth_mask_64"],

            "target_geometry": target["geometry"],
            "target_camera_intrinsics": target["camera_intrinsics"],
            "target_camera_pose": target["camera_pose"],

            # Ground-truth relative pose labels.
            **pose_labels,

            # Sequence metadata.
            "episode_id": window["episode_id"],
            "frame_ids": window["frame_ids"],
            "target_frame_id": window["target_frame_id"],
        }
