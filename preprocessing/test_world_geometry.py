
"""Tests for TinyStream-Nav world geometry transformations."""

import numpy as np

from preprocessing.coordinate_transform import (
    camera_to_world,
    world_to_camera,
)


def test_identity_pose():
    points = np.array(
        [[1, 2, 3], [4, 5, 6]],
        dtype=np.float32,
    )

    pose = np.eye(4, dtype=np.float32)

    world = camera_to_world(points, pose)

    np.testing.assert_allclose(world, points)


def test_translation():
    points = np.array([[1, 2, 3]], dtype=np.float32)

    pose = np.eye(4, dtype=np.float32)
    pose[:3, 3] = [10, 20, 30]

    world = camera_to_world(points, pose)

    np.testing.assert_allclose(
        world,
        [[11, 22, 33]],
    )


def test_rotation():
    points = np.array([[1, 0, 0]], dtype=np.float32)

    pose = np.eye(4, dtype=np.float32)

    # Rotate 90 degrees around the Z axis.
    angle = np.pi / 2

    pose[:3, :3] = [
        [np.cos(angle), -np.sin(angle), 0],
        [np.sin(angle), np.cos(angle), 0],
        [0, 0, 1],
    ]

    world = camera_to_world(points, pose)

    np.testing.assert_allclose(
        world,
        [[0, 1, 0]],
        atol=1e-6,
    )


def test_world_camera_round_trip():
    points = np.array(
        [[1, 2, 3], [4, 5, 6]],
        dtype=np.float32,
    )

    pose = np.eye(4, dtype=np.float32)
    pose[:3, 3] = [5, 10, 15]

    world = camera_to_world(points, pose)

    recovered = world_to_camera(world, pose)

    np.testing.assert_allclose(
        recovered,
        points,
        atol=1e-6,
    )


def test_multiple_points():
    points = np.array(
        [
            [1, 0, 2],
            [0, 1, 2],
            [-1, 0, 2],
        ],
        dtype=np.float32,
    )

    pose = np.eye(4, dtype=np.float32)
    pose[:3, 3] = [2, 3, 4]

    world = camera_to_world(points, pose)

    expected = np.array(
        [
            [3, 3, 6],
            [2, 4, 6],
            [1, 3, 6],
        ],
        dtype=np.float32,
    )

    np.testing.assert_allclose(world, expected)
