
"""Unit tests for TinyStream-Nav geometry processing."""

import numpy as np
import pytest

from preprocessing.geometry_processor import depth_to_point_map


def test_output_shape_and_dtype():
    depth = np.full((4, 5), 2.0, dtype=np.float32)

    points = depth_to_point_map(
        depth, fx=2, fy=2, cx=2, cy=2
    )

    assert points.shape == (4, 5, 3)
    assert points.dtype == np.float32


def test_center_pixel():
    depth = np.full((3, 3), 2.0, dtype=np.float32)

    points = depth_to_point_map(
        depth, fx=2, fy=2, cx=1, cy=1
    )

    np.testing.assert_allclose(
        points[1, 1],
        [0.0, 0.0, 2.0],
    )


def test_right_pixel():
    depth = np.full((3, 3), 2.0, dtype=np.float32)

    points = depth_to_point_map(
        depth, fx=2, fy=2, cx=1, cy=1
    )

    np.testing.assert_allclose(
        points[1, 2],
        [1.0, 0.0, 2.0],
    )


def test_invalid_depth_is_zero():
    depth = np.full((3, 3), 2.0, dtype=np.float32)
    depth[0, 0] = 0.0

    points = depth_to_point_map(
        depth, fx=2, fy=2, cx=1, cy=1
    )

    np.testing.assert_array_equal(
        points[0, 0],
        [0.0, 0.0, 0.0],
    )


def test_invalid_mask_is_zero():
    depth = np.full((3, 3), 2.0, dtype=np.float32)
    mask = np.full((3, 3), 255, dtype=np.uint8)
    mask[0, 0] = 0

    points = depth_to_point_map(
        depth, fx=2, fy=2, cx=1, cy=1,
        valid_mask=mask,
    )

    np.testing.assert_array_equal(
        points[0, 0],
        [0.0, 0.0, 0.0],
    )


def test_invalid_intrinsics():
    depth = np.ones((3, 3), dtype=np.float32)

    with pytest.raises(ValueError):
        depth_to_point_map(
            depth, fx=0, fy=2, cx=1, cy=1
        )


def test_invalid_depth_shape():
    depth = np.ones((3, 3, 1), dtype=np.float32)

    with pytest.raises(ValueError):
        depth_to_point_map(
            depth, fx=2, fy=2, cx=1, cy=1
        )


def test_non_finite_depth():
    depth = np.ones((3, 3), dtype=np.float32)
    depth[0, 0] = np.nan

    with pytest.raises(ValueError):
        depth_to_point_map(
            depth, fx=2, fy=2, cx=1, cy=1
        )
