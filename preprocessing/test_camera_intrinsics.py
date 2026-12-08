
"""Tests for camera intrinsics loading and dataset integration."""

import numpy as np
import pytest
import torch
from PIL import Image

from preprocessing.dataset import TinyStreamDataset
from preprocessing.torch_dataset import TinyStreamTorchDataset
from preprocessing.temporal_dataset import TinyStreamTemporalDataset


ORIGINAL_K = np.array([
    [320.0, 0.0, 320.0],
    [0.0, 320.0, 240.0],
    [0.0, 0.0, 1.0],
], dtype=np.float64)

EXPECTED_K = np.array([
    [224.0, 0.0, 224.0],
    [0.0, 224.0, 168.0],
    [0.0, 0.0, 1.0],
], dtype=np.float32)


@pytest.fixture
def sample_dataset(tmp_path):
    """Create a small synthetic dataset with four consecutive frames."""

    root = tmp_path

    processed = root / "data" / "processed"
    raw = root / "data" / "raw" / "episodes" / "episode_000001"

    directories = [
        processed / "rgb" / "episode_000001",
        processed / "depth" / "episode_000001",
        processed / "masks" / "episode_000001",
        processed / "geometry" / "episode_000001",
        raw / "poses",
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

    for frame in range(4):
        frame_id = f"{frame:06d}"

        Image.new(
            "RGB",
            (448, 336),
            color=(100, 120, 140),
        ).save(
            processed / "rgb" / "episode_000001" / f"{frame_id}.png"
        )

        depth = np.ones((336, 448), dtype=np.float32)
        mask = np.full((336, 448), 255, dtype=np.uint8)
        geometry = np.zeros((336, 448, 3), dtype=np.float32)

        np.save(
            processed / "depth" / "episode_000001" / f"{frame_id}.npy",
            depth,
        )

        np.save(
            processed / "masks" / "episode_000001" / f"{frame_id}_mask.npy",
            mask,
        )

        np.save(
            processed / "geometry" / "episode_000001" / f"{frame_id}.npy",
            geometry,
        )

        np.savez(
            raw / "poses" / f"{frame_id}.npz",
            camera_intrinsics=ORIGINAL_K,
        )

    return root


def test_intrinsics_are_resized_correctly(sample_dataset):
    dataset = TinyStreamDataset(sample_dataset)

    intrinsics = dataset[0]["camera_intrinsics"]

    assert intrinsics.shape == (3, 3)
    assert intrinsics.dtype == np.float32

    np.testing.assert_allclose(
        intrinsics,
        EXPECTED_K,
    )


def test_pytorch_intrinsics(sample_dataset):
    dataset = TinyStreamTorchDataset(sample_dataset)

    intrinsics = dataset[0]["camera_intrinsics"]

    assert isinstance(intrinsics, torch.Tensor)
    assert intrinsics.shape == (3, 3)
    assert intrinsics.dtype == torch.float32

    np.testing.assert_allclose(
        intrinsics.numpy(),
        EXPECTED_K,
    )


def test_temporal_intrinsics(sample_dataset):
    dataset = TinyStreamTemporalDataset(
        sample_dataset,
        sequence_length=3,
    )

    sample = dataset[0]

    input_intrinsics = sample["camera_intrinsics_sequence"]
    target_intrinsics = sample["target_camera_intrinsics"]

    assert input_intrinsics.shape == (3, 3, 3)
    assert target_intrinsics.shape == (3, 3)

    assert input_intrinsics.dtype == torch.float32
    assert target_intrinsics.dtype == torch.float32

    for matrix in input_intrinsics:
        np.testing.assert_allclose(
            matrix.numpy(),
            EXPECTED_K,
        )

    np.testing.assert_allclose(
        target_intrinsics.numpy(),
        EXPECTED_K,
    )


def test_missing_intrinsics_raises_error(sample_dataset):
    pose_path = (
        sample_dataset
        / "data" / "raw" / "episodes"
        / "episode_000001" / "poses" / "000000.npz"
    )

    np.savez(
        pose_path,
        other_field=np.array([1]),
    )

    dataset = TinyStreamDataset(sample_dataset)

    with pytest.raises(ValueError, match="camera intrinsics"):
        dataset[0]


def test_invalid_intrinsics_shape_raises_error(sample_dataset):
    pose_path = (
        sample_dataset
        / "data" / "raw" / "episodes"
        / "episode_000001" / "poses" / "000000.npz"
    )

    np.savez(
        pose_path,
        camera_intrinsics=np.eye(2),
    )

    dataset = TinyStreamDataset(sample_dataset)

    with pytest.raises(ValueError, match="shape"):
        dataset[0]


def test_non_finite_intrinsics_raise_error(sample_dataset):
    pose_path = (
        sample_dataset
        / "data" / "raw" / "episodes"
        / "episode_000001" / "poses" / "000000.npz"
    )

    invalid_matrix = ORIGINAL_K.copy()
    invalid_matrix[0, 0] = np.nan

    np.savez(
        pose_path,
        camera_intrinsics=invalid_matrix,
    )

    dataset = TinyStreamDataset(sample_dataset)

    with pytest.raises(ValueError, match="Non-finite"):
        dataset[0]
