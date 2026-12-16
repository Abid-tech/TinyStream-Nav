"""Shared geometry math for TinyStream-Nav.

Owner: Member A. Phase 1 (teacher AND ground-truth labels), Phase 2 (losses,
pose head) and Phase 3 (localization) must all call THESE functions, never
their own copies. If two people write their own relative-pose code, the
teacher and GT labels will silently disagree.

Conventions (see contracts.Conventions):
    * Camera frame: OpenCV (x right, y down, z forward).
    * Absolute poses: camera-to-world 4x4, T_wc.
    * Relative pose of pair (t-1, t): T_rel = inv(T_w_{t-1}) @ T_w_t.
    * Units: metres, radians.

All functions accept batched tensors: any leading dims "..." are allowed.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

from tinystream.common.contracts import MIN_TRANSLATION_M

# Flips y and z: OpenGL camera (x right, y up, z backward) <-> OpenCV camera.
_GL_TO_CV = (1.0, -1.0, -1.0)


# ---------------------------------------------------------------------------
# Building and inverting poses
# ---------------------------------------------------------------------------

def make_pose(R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """[..., 3, 3] rotation + [..., 3] translation -> [..., 4, 4] pose."""
    T = torch.zeros(R.shape[:-2] + (4, 4), dtype=R.dtype, device=R.device)
    T[..., :3, :3] = R
    T[..., :3, 3] = t
    T[..., 3, 3] = 1.0
    return T


def split_pose(T: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """[..., 4, 4] -> (R [..., 3, 3], t [..., 3])."""
    return T[..., :3, :3], T[..., :3, 3]


def invert_pose(T: torch.Tensor) -> torch.Tensor:
    """Exact inverse of a rigid transform (uses R^T, not a general inverse)."""
    R, t = split_pose(T)
    R_inv = R.transpose(-1, -2)
    t_inv = -(R_inv @ t.unsqueeze(-1)).squeeze(-1)
    return make_pose(R_inv, t_inv)


# ---------------------------------------------------------------------------
# Relative poses
# ---------------------------------------------------------------------------

def relative_pose(T_w_prev: torch.Tensor, T_w_curr: torch.Tensor) -> torch.Tensor:
    """Motion of the camera from prev to curr, expressed in the prev camera frame.

    T_rel = inv(T_w_prev) @ T_w_curr. Moving 0.25 m straight ahead gives
    translation [0, 0, 0.25]; R_rel = R_prev^T @ R_curr.
    """
    return invert_pose(T_w_prev) @ T_w_curr


def relative_poses_from_trajectory(T_wc: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """[..., N, 4, 4] absolute poses -> (R [..., N-1, 3, 3], t [..., N-1, 3]) for pairs (i, i+1)."""
    T_rel = relative_pose(T_wc[..., :-1, :, :], T_wc[..., 1:, :, :])
    return split_pose(T_rel)


def translation_to_direction_magnitude(
    t: torch.Tensor, min_translation: float = MIN_TRANSLATION_M
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split translation [..., 3] into (unit direction [..., 3], magnitude [..., 1], valid [...]).

    Rotation-only steps (magnitude < min_translation) get direction = 0 and
    valid = False, because their direction is undefined. Use `valid` as dir_mask.
    """
    mag = torch.linalg.vector_norm(t, dim=-1, keepdim=True)
    valid = mag.squeeze(-1) >= min_translation
    safe_mag = torch.clamp(mag, min=1e-12)
    direction = torch.where(valid.unsqueeze(-1), t / safe_mag, torch.zeros_like(t))
    return direction, mag, valid


def integrate_relative_poses(R_rel: torch.Tensor, t_rel: torch.Tensor,
                             T_w0: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Chain relative poses [N-1, ...] into absolute poses [N, 4, 4] (unbatched).

    Inverse of relative_poses_from_trajectory. Phase 3 localization uses this with
    predicted rotation and direction * magnitude. T_w0 defaults to identity.
    """
    n = R_rel.shape[0]
    if T_w0 is None:
        T_w0 = torch.eye(4, dtype=R_rel.dtype, device=R_rel.device)
    poses = [T_w0]
    for i in range(n):
        poses.append(poses[-1] @ make_pose(R_rel[i], t_rel[i]))
    return torch.stack(poses, dim=0)


# ---------------------------------------------------------------------------
# Rotation representations
# ---------------------------------------------------------------------------

def rotation_6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    """6D representation [..., 6] -> rotation matrix [..., 3, 3] (Zhou et al. 2019).

    Gram-Schmidt on the two 3-vectors; they become the first two ROWS
    (same convention as pytorch3d). Always returns a proper rotation.
    """
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = a1 / torch.clamp(torch.linalg.vector_norm(a1, dim=-1, keepdim=True), min=1e-8)
    b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = b2 / torch.clamp(torch.linalg.vector_norm(b2, dim=-1, keepdim=True), min=1e-8)
    b3 = torch.linalg.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def matrix_to_rotation_6d(R: torch.Tensor) -> torch.Tensor:
    """Rotation matrix [..., 3, 3] -> 6D [..., 6] (first two rows)."""
    return R[..., :2, :].reshape(R.shape[:-2] + (6,))


def axis_angle_to_matrix(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues formula. axis [..., 3] (any length), angle [...] in radians."""
    axis = axis / torch.linalg.vector_norm(axis, dim=-1, keepdim=True)
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    c, s = torch.cos(angle), torch.sin(angle)
    C = 1.0 - c
    rows = (
        torch.stack((c + x * x * C, x * y * C - z * s, x * z * C + y * s), dim=-1),
        torch.stack((y * x * C + z * s, c + y * y * C, y * z * C - x * s), dim=-1),
        torch.stack((z * x * C - y * s, z * y * C + x * s, c + z * z * C), dim=-1),
    )
    return torch.stack(rows, dim=-2)


def quaternion_to_matrix(q_wxyz: torch.Tensor) -> torch.Tensor:
    """Quaternion [..., 4] in (w, x, y, z) order -> rotation matrix [..., 3, 3].

    Habitat: quaternion.as_float_array(agent_state.rotation) is (w, x, y, z).
    """
    q = q_wxyz / torch.linalg.vector_norm(q_wxyz, dim=-1, keepdim=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    rows = (
        torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)), dim=-1),
        torch.stack((2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)), dim=-1),
        torch.stack((2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), dim=-1),
    )
    return torch.stack(rows, dim=-2)


# ---------------------------------------------------------------------------
# Errors (used by losses in Phase 2 and metrics in Phase 3)
# ---------------------------------------------------------------------------

def rotation_geodesic_angle(R1: torch.Tensor, R2: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Angle in radians of R1^T R2, shape [...]. eps keeps acos's gradient finite."""
    R = R1.transpose(-1, -2) @ R2
    trace = torch.diagonal(R, dim1=-2, dim2=-1).sum(-1)
    cos = torch.clamp((trace - 1.0) / 2.0, -1.0 + eps, 1.0 - eps)
    return torch.acos(cos)


def direction_angle(d1: torch.Tensor, d2: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Angle in radians between two direction vectors [..., 3] (any lengths)."""
    n1 = torch.clamp(torch.linalg.vector_norm(d1, dim=-1), min=1e-12)
    n2 = torch.clamp(torch.linalg.vector_norm(d2, dim=-1), min=1e-12)
    cos = torch.clamp((d1 * d2).sum(-1) / (n1 * n2), -1.0 + eps, 1.0 - eps)
    return torch.acos(cos)


# ---------------------------------------------------------------------------
# Converting Habitat and VGGT poses into the project convention
# ---------------------------------------------------------------------------

def opengl_c2w_to_opencv_c2w(T_wc_gl: torch.Tensor) -> torch.Tensor:
    """Camera-to-world with an OpenGL camera -> camera-to-world with an OpenCV camera.

    Only the camera axes change (flip y and z); the world frame stays the same.
    """
    flip = torch.diag(torch.tensor((*_GL_TO_CV, 1.0), dtype=T_wc_gl.dtype,
                                   device=T_wc_gl.device))
    return T_wc_gl @ flip


def habitat_camera_pose_to_c2w(position: torch.Tensor, rotation_wxyz: torch.Tensor) -> torch.Tensor:
    """Habitat SENSOR state -> project camera-to-world pose [..., 4, 4].

    Use the sensor state, not the agent state, so the camera height is included:
        s = sim.get_agent(0).get_state().sensor_states["rgb"]
        position = torch.tensor(s.position)                          # [3], metres
        rotation_wxyz = torch.tensor(quaternion.as_float_array(s.rotation))  # [4]
    Habitat cameras are OpenGL-style (look down -z), so this flips to OpenCV.
    """
    T_gl = make_pose(quaternion_to_matrix(rotation_wxyz), position)
    return opengl_c2w_to_opencv_c2w(T_gl)


def vggt_extrinsic_to_c2w(extrinsic: torch.Tensor) -> torch.Tensor:
    """VGGT extrinsic [..., 3, 4] (world-to-camera, OpenCV) -> camera-to-world [..., 4, 4].

    VGGT's world frame is the first frame of its input window and its
    translation scale is arbitrary, so only rotation and translation
    DIRECTION from VGGT are used as supervision.
    """
    T_cw = make_pose(extrinsic[..., :3, :3], extrinsic[..., :3, 3])
    return invert_pose(T_cw)


# ---------------------------------------------------------------------------
# Intrinsics
# ---------------------------------------------------------------------------

def intrinsics_from_hfov(width: int, height: int, hfov_deg: float,
                         dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Pinhole K [3, 3] for a Habitat camera with horizontal FOV hfov_deg (square pixels)."""
    fx = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return torch.tensor(
        [[fx, 0.0, width / 2.0],
         [0.0, fx, height / 2.0],
         [0.0, 0.0, 1.0]], dtype=dtype)


def resize_intrinsics(K: torch.Tensor, old_hw: Tuple[int, int], new_hw: Tuple[int, int]) -> torch.Tensor:
    """Rescale K [..., 3, 3] when an image is resized from old_hw to new_hw (no crop)."""
    sy = new_hw[0] / old_hw[0]
    sx = new_hw[1] / old_hw[1]
    K = K.clone()
    K[..., 0, :] = K[..., 0, :] * sx
    K[..., 1, :] = K[..., 1, :] * sy
    return K
