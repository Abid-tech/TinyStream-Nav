"""Unit tests for tinystream.common.geometry. Run: pytest tests/test_geometry.py -v"""

import math

import torch

from tinystream.common import geometry as G

DT = torch.float64
ATOL = 1e-6


def _habitat_pose(x, y, z, yaw_deg):
    """Habitat sensor pose: position + yaw about world +y (positive yaw = turn left)."""
    half = math.radians(yaw_deg) / 2
    q = torch.tensor([math.cos(half), 0.0, math.sin(half), 0.0], dtype=DT)  # (w, x, y, z)
    return G.habitat_camera_pose_to_c2w(torch.tensor([x, y, z], dtype=DT), q)


def _random_rotations(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return G.rotation_6d_to_matrix(torch.randn(n, 6, generator=g, dtype=DT))


# --- basic pose algebra -----------------------------------------------------

def test_identity_relative_pose():
    T = _habitat_pose(1.0, 1.5, -2.0, 30.0)
    T_rel = G.relative_pose(T, T)
    assert torch.allclose(T_rel, torch.eye(4, dtype=DT), atol=ATOL)


def test_invert_pose_roundtrip():
    R = _random_rotations(5)
    t = torch.randn(5, 3, dtype=DT)
    T = G.make_pose(R, t)
    eye = torch.eye(4, dtype=DT).expand(5, 4, 4)
    assert torch.allclose(G.invert_pose(T) @ T, eye, atol=ATOL)
    assert torch.allclose(T @ G.invert_pose(T), eye, atol=ATOL)


# --- the convention itself: these are the tests that matter most ------------

def test_forward_step_is_plus_z():
    """Habitat forward 0.25 m (world -z at yaw 0) must be +z = [0, 0, 0.25] in OpenCV."""
    T0 = _habitat_pose(0.0, 1.5, 0.0, 0.0)
    T1 = _habitat_pose(0.0, 1.5, -0.25, 0.0)
    R, t = G.relative_poses_from_trajectory(torch.stack([T0, T1]))
    assert torch.allclose(R[0], torch.eye(3, dtype=DT), atol=ATOL)
    assert torch.allclose(t[0], torch.tensor([0.0, 0.0, 0.25], dtype=DT), atol=ATOL)
    d, m, valid = G.translation_to_direction_magnitude(t)
    assert torch.allclose(d[0], torch.tensor([0.0, 0.0, 1.0], dtype=DT), atol=ATOL)
    assert abs(float(m[0, 0]) - 0.25) < ATOL
    assert bool(valid[0])


def test_forward_step_after_turning():
    """Forward motion is +z in the camera frame whatever the world heading."""
    yaw = 57.0
    T0 = _habitat_pose(2.0, 1.5, 3.0, yaw)
    # Habitat forward direction at this yaw is R_y(yaw) @ [0, 0, -1]
    fwd = torch.tensor([-math.sin(math.radians(yaw)), 0.0, -math.cos(math.radians(yaw))], dtype=DT)
    p1 = torch.tensor([2.0, 1.5, 3.0], dtype=DT) + 0.25 * fwd
    T1 = _habitat_pose(float(p1[0]), float(p1[1]), float(p1[2]), yaw)
    _, t = G.relative_poses_from_trajectory(torch.stack([T0, T1]))
    assert torch.allclose(t[0], torch.tensor([0.0, 0.0, 0.25], dtype=DT), atol=ATOL)


def test_left_turn_moves_scene_right():
    """After a 90 deg left turn, the point that was straight ahead is now to the right (+x)."""
    T0 = _habitat_pose(0.0, 1.5, 0.0, 0.0)
    T1 = _habitat_pose(0.0, 1.5, 0.0, 90.0)
    T_rel = G.relative_pose(T0, T1)
    R, t = G.split_pose(T_rel)
    assert abs(math.degrees(float(G.rotation_geodesic_angle(torch.eye(3, dtype=DT), R))) - 90) < 1e-3
    p_prev = torch.tensor([0.0, 0.0, 1.0], dtype=DT)            # 1 m ahead in prev camera
    p_curr = R.transpose(-1, -2) @ (p_prev - t)                  # same point in curr camera
    assert torch.allclose(p_curr, torch.tensor([1.0, 0.0, 0.0], dtype=DT), atol=ATOL)


def test_rotation_only_step_has_invalid_direction():
    T0 = _habitat_pose(0.0, 1.5, 0.0, 0.0)
    T1 = _habitat_pose(0.0, 1.5, 0.0, 10.0)
    _, t = G.relative_poses_from_trajectory(torch.stack([T0, T1]))
    d, m, valid = G.translation_to_direction_magnitude(t)
    assert not bool(valid[0])
    assert float(m[0, 0]) < 1e-9
    assert torch.allclose(d[0], torch.zeros(3, dtype=DT))


# --- chaining ---------------------------------------------------------------

def test_relative_then_integrate_reproduces_trajectory():
    n = 20
    T_wc = G.make_pose(_random_rotations(n, seed=1), torch.randn(n, 3, dtype=DT))
    R_rel, t_rel = G.relative_poses_from_trajectory(T_wc)
    T_rebuilt = G.integrate_relative_poses(R_rel, t_rel, T_w0=T_wc[0])
    assert torch.allclose(T_rebuilt, T_wc, atol=1e-5)


def test_direction_times_magnitude_rebuilds_translation():
    t = torch.randn(10, 3, dtype=DT)
    d, m, valid = G.translation_to_direction_magnitude(t)
    assert bool(valid.all())
    assert torch.allclose(d * m, t, atol=ATOL)


def test_batched_relative_poses():
    T_wc = G.make_pose(_random_rotations(2 * 5).reshape(2, 5, 3, 3), torch.randn(2, 5, 3, dtype=DT))
    R, t = G.relative_poses_from_trajectory(T_wc)
    assert R.shape == (2, 4, 3, 3) and t.shape == (2, 4, 3)


# --- rotation representations ------------------------------------------------

def test_6d_gives_proper_rotations():
    R = G.rotation_6d_to_matrix(torch.randn(100, 6, dtype=DT))
    eye = torch.eye(3, dtype=DT).expand(100, 3, 3)
    assert torch.allclose(R.transpose(-1, -2) @ R, eye, atol=ATOL)
    assert torch.allclose(torch.linalg.det(R), torch.ones(100, dtype=DT), atol=ATOL)


def test_6d_roundtrip():
    R = _random_rotations(50, seed=2)
    assert torch.allclose(G.rotation_6d_to_matrix(G.matrix_to_rotation_6d(R)), R, atol=ATOL)


def test_axis_angle_matches_quaternion():
    angle = torch.tensor(0.7, dtype=DT)
    axis = torch.tensor([0.0, 1.0, 0.0], dtype=DT)
    q = torch.tensor([math.cos(0.35), 0.0, math.sin(0.35), 0.0], dtype=DT)
    assert torch.allclose(G.axis_angle_to_matrix(axis, angle), G.quaternion_to_matrix(q), atol=ATOL)


def test_geodesic_angle_known_values():
    eye = torch.eye(3, dtype=DT)
    for deg in (5.0, 30.0, 90.0, 170.0):
        R = G.axis_angle_to_matrix(torch.tensor([1.0, 2.0, 3.0], dtype=DT),
                                   torch.tensor(math.radians(deg), dtype=DT))
        assert abs(math.degrees(float(G.rotation_geodesic_angle(eye, R))) - deg) < 1e-3


def test_direction_angle():
    a = torch.tensor([1.0, 0.0, 0.0], dtype=DT)
    b = torch.tensor([0.0, 2.0, 0.0], dtype=DT)
    assert abs(float(G.direction_angle(a, b)) - math.pi / 2) < 1e-3


# --- VGGT and intrinsics -----------------------------------------------------

def test_vggt_extrinsic_is_world_to_camera():
    T_wc = G.make_pose(_random_rotations(3, seed=3), torch.randn(3, 3, dtype=DT))
    extrinsic = G.invert_pose(T_wc)[..., :3, :]          # what VGGT outputs
    assert torch.allclose(G.vggt_extrinsic_to_c2w(extrinsic), T_wc, atol=ATOL)


def test_intrinsics_from_hfov():
    K = G.intrinsics_from_hfov(256, 256, 90.0, dtype=DT)
    assert abs(float(K[0, 0]) - 128.0) < 1e-6 and abs(float(K[1, 1]) - 128.0) < 1e-6
    assert float(K[0, 2]) == 128.0 and float(K[1, 2]) == 128.0


def test_resize_intrinsics():
    K = G.intrinsics_from_hfov(256, 256, 90.0, dtype=DT)
    K64 = G.resize_intrinsics(K, (256, 256), (64, 64))
    assert abs(float(K64[0, 0]) - 32.0) < 1e-6 and float(K64[0, 2]) == 32.0
    assert float(K64[2, 2]) == 1.0
