"""Tests for the VGGT teacher pipeline. No GPU and no VGGT install needed:
a fake teacher built from a known trajectory stands in for VGGT.

Run: pytest tests/test_teacher.py -v
"""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from tinystream.common import geometry as G
from tinystream.data import teacher as TCH

ROOT = Path(__file__).resolve().parents[1]
VGGT_SCALE = 3.7          # VGGT's translation units are arbitrary; fake one scale
DEPTH_SCALE = 0.5         # and its depth scale


def _load_check_module():
    spec = importlib.util.spec_from_file_location("check_teacher", ROOT / "scripts" / "check_teacher.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- a synthetic Habitat episode ------------------------------------------------

ACTIONS = ["move_forward", "move_forward", "turn_left", "move_forward", "turn_right",
           "turn_right", "move_forward", "move_forward", "turn_left", "move_forward"]


def _habitat_gl_trajectory(actions=ACTIONS):
    """Agent poses like Habitat: forward = -z at yaw 0, left turn = +yaw about +y. Camera 1.5 m up."""
    yaw, pos, poses = 0.0, np.array([1.0, 0.0, 2.0]), []

    def cam():
        R = G.axis_angle_to_matrix(torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64),
                                   torch.tensor(yaw, dtype=torch.float64))
        return G.make_pose(R, torch.from_numpy(pos + [0.0, 1.5, 0.0])).numpy()

    poses.append(cam())
    for a in actions:
        if a == "move_forward":
            pos = pos + 0.25 * np.array([-math.sin(yaw), 0.0, -math.cos(yaw)])
        elif a == "turn_left":
            yaw += math.radians(10)
        elif a == "turn_right":
            yaw -= math.radians(10)
        poses.append(cam())
    return np.stack(poses)


def _write_episode(ep_dir: Path, T_gl: np.ndarray, hw=(48, 64)):
    rng = np.random.default_rng(0)
    K = G.intrinsics_from_hfov(hw[1], hw[0], 90.0, dtype=torch.float64).numpy()
    (ep_dir / "poses").mkdir(parents=True)
    (ep_dir / "depth").mkdir()
    for i, T in enumerate(T_gl):
        np.savez(ep_dir / "poses" / f"{i:06d}.npz", camera_pose=T, camera_intrinsics=K)
        d = rng.uniform(0.5, 6.0, hw).astype(np.float32)
        d[:3, :5] = 0.0                                    # some invalid pixels
        np.save(ep_dir / "depth" / f"{i:06d}.npy", d)
    acts = [{"index": i, "action": a, "source_frame": i, "target_frame": i + 1,
             "blocked_movement": False, "displacement_m": 0.25 if a == "move_forward" else 0.0}
            for i, a in enumerate(ACTIONS)]
    (ep_dir / "actions.json").write_text(json.dumps(acts))


def _fake_teacher(T_cv: np.ndarray, depth_fn=None, seen=None):
    """Behaves like VGGT: world = first frame of the window, arbitrary scale, OpenCV w2c."""
    T_cv = torch.from_numpy(T_cv)

    def predict(images):
        idx = [int(round(float(v))) for v in images[:, 0, 0, 0]]
        if seen is not None:
            seen.append(idx)
        T_first_inv = G.invert_pose(T_cv[idx[0]])
        rel = torch.stack([T_first_inv @ T_cv[i] for i in idx])
        R, t = G.split_pose(rel)
        w2c = G.invert_pose(G.make_pose(R, t * VGGT_SCALE))
        hw = (39, 52)
        depth = torch.stack([torch.from_numpy(depth_fn(i, hw)) if depth_fn else torch.ones(hw)
                             for i in idx])
        K = G.intrinsics_from_hfov(hw[1], hw[0], 90.0)
        return {"extrinsic": w2c[:, :3, :], "intrinsic": torch.stack([K] * len(idx)),
                "depth": depth, "depth_conf": torch.ones(len(idx), *hw)}
    return predict


def _index_images(n):
    return torch.from_numpy(np.arange(n, dtype=np.float32).reshape(n, 1, 1, 1))


# --- tests ---------------------------------------------------------------------

def test_window_bounds():
    assert TCH.window_bounds(0, 4) == (0, 1)
    assert TCH.window_bounds(2, 4) == (0, 3)
    assert TCH.window_bounds(9, 4) == (6, 10)
    with pytest.raises(ValueError):
        TCH.window_bounds(3, 0)


def test_teacher_never_sees_future_frames():
    T_cv = G.opengl_c2w_to_opencv_c2w(torch.from_numpy(_habitat_gl_trajectory())).numpy()
    n, W, seen = len(T_cv), 4, []
    TCH.run_teacher_on_episode(_index_images(n), _fake_teacher(T_cv, seen=seen), window=W)
    for t, idx in enumerate(seen):
        assert idx == list(range(max(0, t - W + 1), t + 1)), f"frame {t} saw {idx}"


def test_teacher_relative_poses_match_ground_truth():
    T_cv = G.opengl_c2w_to_opencv_c2w(torch.from_numpy(_habitat_gl_trajectory())).numpy()
    n = len(T_cv)
    out = TCH.run_teacher_on_episode(_index_images(n), _fake_teacher(T_cv), window=4)
    R_gt, t_gt = G.relative_poses_from_trajectory(torch.from_numpy(T_cv))
    d_gt, _, moved = G.translation_to_direction_magnitude(t_gt)

    assert out["rel_rotation"].shape == (n, 3, 3)
    assert not out["pair_valid"][0] and out["pair_valid"][1:].all()
    assert np.allclose(out["rel_rotation"][1:], R_gt.numpy(), atol=1e-5)
    assert np.allclose(out["rel_dir"][1:][moved.numpy()], d_gt.numpy()[moved.numpy()], atol=1e-5)
    # raw translation keeps VGGT's scale, which is why only the direction is used
    assert np.allclose(out["rel_trans"][1:], VGGT_SCALE * t_gt.numpy(), atol=1e-4)


def test_cache_roundtrip(tmp_path):
    T_cv = G.opengl_c2w_to_opencv_c2w(torch.from_numpy(_habitat_gl_trajectory())).numpy()
    out = TCH.run_teacher_on_episode(_index_images(len(T_cv)), _fake_teacher(T_cv), window=4)
    info = TCH.TeacherRunInfo(checkpoint="fake", window=4, dtype="float32", input_hw=(39, 52))
    TCH.save_episode_cache(str(tmp_path), "episode_000001", out, info)
    assert TCH.is_cached(str(tmp_path), "episode_000001")
    back = TCH.load_episode_cache(str(tmp_path), "episode_000001")
    assert back["meta"]["window"] == 4 and back["meta"]["num_frames"] == len(T_cv)
    assert np.array_equal(back["rel_rotation"], out["rel_rotation"])
    assert not list(tmp_path.glob("*.tmp"))


def test_check_script_passes_for_a_correct_teacher(tmp_path):
    """End to end: synthetic Habitat episode -> fake teacher -> check_teacher all PASS."""
    check = _load_check_module()
    ep_dir = tmp_path / "episodes" / "episode_000001"
    T_gl = _habitat_gl_trajectory()
    _write_episode(ep_dir, T_gl)
    T_cv = G.opengl_c2w_to_opencv_c2w(torch.from_numpy(T_gl)).numpy()

    def depth_fn(i, hw):   # teacher depth = GT depth in a different scale
        gt = np.load(ep_dir / "depth" / f"{i:06d}.npy")
        return (check.resize_nearest(gt, hw) * DEPTH_SCALE).astype(np.float32)

    out = TCH.run_teacher_on_episode(_index_images(len(T_gl)), _fake_teacher(T_cv, depth_fn), window=4)
    r = check.check_episode(ep_dir, out)
    assert r["forward_max_dev_m"] < 1e-6          # Habitat forward == +z 0.25 m
    assert r["turn_sign_agreement"] == 1.0
    assert r["rot_err_deg_median"] < 0.01
    assert r["dir_err_deg_median"] < 0.01
    assert r["depth_absrel_median"] < 1e-3        # float16 cache rounding only


def test_check_script_catches_wrong_conversion(tmp_path):
    """If camera_pose were NOT OpenGL, the forward check must fail loudly."""
    check = _load_check_module()
    ep_dir = tmp_path / "episodes" / "episode_000001"
    T_gl = _habitat_gl_trajectory()
    T_wrong = G.opengl_c2w_to_opencv_c2w(torch.from_numpy(T_gl)).numpy()  # already flipped
    _write_episode(ep_dir, T_wrong)
    out = TCH.run_teacher_on_episode(_index_images(len(T_gl)), _fake_teacher(T_wrong), window=4)
    r = check.check_episode(ep_dir, out)
    assert r["forward_max_dev_m"] > 0.4
