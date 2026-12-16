
"""Integration tests for CV-to-Habitat world geometry."""

import numpy as np

from preprocessing.geometry_processor import depth_to_point_map
from preprocessing.coordinate_transform import (
    cv_to_habitat,
    habitat_to_cv,
    camera_to_world,
    world_to_camera,
)


def test_cv_habitat_world_round_trip():
    # Small synthetic depth image.
    depth = np.array(
        [
            [2.0, 3.0, 0.0],
            [4.0, 2.5, 1.5],
        ],
        dtype=np.float32,
    )

    mask = np.array(
        [
            [255, 255, 0],
            [255, 255, 255],
        ],
        dtype=np.uint8,
    )

    # Synthetic camera intrinsics.
    fx, fy = 100.0, 100.0
    cx, cy = 1.0, 0.5

    points_cv = depth_to_point_map(
        depth, fx, fy, cx, cy, mask
    )

    # Invalid pixels must remain zero.
    np.testing.assert_array_equal(
        points_cv[0, 2],
        [0.0, 0.0, 0.0],
    )

    valid_points = points_cv[mask == 255]

    # CV camera -> Habitat camera.
    points_habitat = cv_to_habitat(valid_points)

    # Use a non-identity camera pose.
    angle = 0.4
    pose = np.eye(4, dtype=np.float32)

    pose[:3, :3] = [
        [np.cos(angle), 0.0, np.sin(angle)],
        [0.0, 1.0, 0.0],
        [-np.sin(angle), 0.0, np.cos(angle)],
    ]

    pose[:3, 3] = [5.0, -0.1, 4.0]

    # Habitat camera -> world.
    world_points = camera_to_world(
        points_habitat, pose
    )

    assert np.isfinite(world_points).all()

    # World -> Habitat camera -> CV camera.
    recovered_habitat = world_to_camera(
        world_points, pose
    )

    recovered_cv = habitat_to_cv(
        recovered_habitat
    )

    np.testing.assert_allclose(
        recovered_cv,
        valid_points,
        atol=1e-5,
    )
