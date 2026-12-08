
"""Coordinate transformations for TinyStream-Nav."""

import numpy as np


# Provisional conversion from computer-vision coordinates
# (X right, Y down, Z forward) to Habitat coordinates.
CV_TO_HABITAT = np.diag([1.0, -1.0, -1.0]).astype(np.float32)

HABITAT_TO_CV = CV_TO_HABITAT.copy()


def _validate_points(points):
    """Validate an array of 3D points."""

    points = np.asarray(points, dtype=np.float32)

    if points.ndim < 1 or points.shape[-1] != 3:
        raise ValueError("Points must have shape (..., 3).")

    if not np.all(np.isfinite(points)):
        raise ValueError("Points contain NaN or infinity.")

    return points


def _validate_pose(pose):
    """Validate a 4x4 homogeneous transformation matrix."""

    pose = np.asarray(pose, dtype=np.float32)

    if pose.shape != (4, 4):
        raise ValueError("Pose must have shape (4, 4).")

    if not np.all(np.isfinite(pose)):
        raise ValueError("Pose contains NaN or infinity.")

    if not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-5):
        raise ValueError("Invalid homogeneous transformation matrix.")

    return pose


def cv_to_habitat(points):
    """Convert CV coordinates to Habitat coordinates."""

    points = _validate_points(points)

    return (points @ CV_TO_HABITAT.T).astype(np.float32)


def habitat_to_cv(points):
    """Convert Habitat coordinates to CV coordinates."""

    points = _validate_points(points)

    return (points @ HABITAT_TO_CV.T).astype(np.float32)


def camera_to_world(points, camera_pose):
    """Transform camera-coordinate points into world coordinates."""

    points = _validate_points(points)
    camera_pose = _validate_pose(camera_pose)

    homogeneous = np.concatenate(
        [
            points,
            np.ones((*points.shape[:-1], 1), dtype=np.float32),
        ],
        axis=-1,
    )

    world_points = homogeneous @ camera_pose.T

    return world_points[..., :3].astype(np.float32)


def world_to_camera(points, camera_pose):
    """Transform world-coordinate points into camera coordinates."""

    points = _validate_points(points)
    camera_pose = _validate_pose(camera_pose)

    inverse_pose = np.linalg.inv(camera_pose)

    homogeneous = np.concatenate(
        [
            points,
            np.ones((*points.shape[:-1], 1), dtype=np.float32),
        ],
        axis=-1,
    )

    camera_points = homogeneous @ inverse_pose.T

    return camera_points[..., :3].astype(np.float32)
