
"""Unit tests for TinyStream-Nav coordinate transformations."""

import numpy as np
import pytest

from preprocessing.coordinate_transform import (
    cv_to_habitat,
    habitat_to_cv,
    camera_to_world,
    world_to_camera,
)


def test_cv_to_habitat():
    points = np.array([[1, 2, 3]], dtype=np.float32)

    result = cv_to_habitat(points)

    np.testing.assert_allclose(result, [[1, -2, -3]])


def test_habitat_to_cv():
    points = np.array([[1, -2, -3]], dtype=np.float32)

    result = habitat_to_cv(points)

    np.testing.assert_allclose(result, [[1, 2, 3]])


def test_coordinate_conversion_round_trip():
    points = np.array([[1, 2, 3]], dtype=np.float32)

    converted = cv_to_habitat(points)
    recovered = habitat_to_cv(converted)

    np.testing.assert_allclose(recovered, points)


def test_camera_to_world():
    points = np.array([[1, 2, 3]], dtype=np.float32)

    pose = np.eye(4, dtype=np.float32)
    pose[:3, 3] = [10, 20, 30]

    result = camera_to_world(points, pose)

    np.testing.assert_allclose(result, [[11, 22, 33]])


def test_world_to_camera():
    points = np.array([[11, 22, 33]], dtype=np.float32)

    pose = np.eye(4, dtype=np.float32)
    pose[:3, 3] = [10, 20, 30]

    result = world_to_camera(points, pose)

    np.testing.assert_allclose(result, [[1, 2, 3]])


def test_camera_world_round_trip():
    points = np.array([[1, 2, 3]], dtype=np.float32)

    pose = np.eye(4, dtype=np.float32)
    pose[:3, 3] = [10, 20, 30]

    world = camera_to_world(points, pose)
    recovered = world_to_camera(world, pose)

    np.testing.assert_allclose(recovered, points)


def test_invalid_point_shape():
    points = np.array([[1, 2]], dtype=np.float32)

    with pytest.raises(ValueError):
        cv_to_habitat(points)


def test_invalid_pose_shape():
    points = np.array([[1, 2, 3]], dtype=np.float32)
    pose = np.eye(3, dtype=np.float32)

    with pytest.raises(ValueError):
        camera_to_world(points, pose)


def test_invalid_homogeneous_matrix():
    points = np.array([[1, 2, 3]], dtype=np.float32)
    pose = np.eye(4, dtype=np.float32)
    pose[3, 0] = 1

    with pytest.raises(ValueError):
        camera_to_world(points, pose)


def test_non_finite_points():
    points = np.array([[1, np.nan, 3]], dtype=np.float32)

    with pytest.raises(ValueError):
        cv_to_habitat(points)
