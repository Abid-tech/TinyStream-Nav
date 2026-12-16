"""Check VGGT teacher labels against Habitat ground truth (Phase 1, Part B).

Usage (from the repo root, no GPU needed):
    python scripts/check_teacher.py --config configs/teacher.yaml

What it checks, per episode and overall:
  1. Habitat conversion: every move_forward step must come out as about
     [0, 0, +0.25] m in the project (OpenCV) convention. If this fails, the
     OpenGL->OpenCV conversion assumption about A's camera_pose is wrong.
  2. Turn direction: teacher and GT must agree on left vs right for every turn.
  3. Rotation error (deg) between teacher and GT relative rotations.
  4. Translation-direction error (deg) on pairs that actually moved.
  5. Depth: teacher depth scale-aligned (median) to Habitat metric depth -> AbsRel, delta<1.25.
  6. Focal length: VGGT-predicted fx vs the true fx at VGGT resolution.
Writes a JSON report next to the cache.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tinystream.common import geometry as G  # noqa: E402
from tinystream.common.contracts import MIN_TRANSLATION_M  # noqa: E402
from tinystream.data import teacher as TCH  # noqa: E402

FORWARD_STEP_M = 0.25


def load_actions(path: Path):
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        for key in ("actions", "transitions"):
            if key in data:
                return data[key]
        raise ValueError(f"{path}: cannot find the action list")
    return data


def gt_camera_c2w(ep_dir: Path) -> np.ndarray:
    """Habitat camera_pose (world-from-camera, OpenGL camera axes) -> project convention."""
    files = sorted((ep_dir / "poses").glob("*.npz"))
    T = np.stack([np.load(f)["camera_pose"] for f in files]).astype(np.float64)
    return G.opengl_c2w_to_opencv_c2w(torch.from_numpy(T)).numpy()


def gt_intrinsics(ep_dir: Path) -> np.ndarray:
    first = sorted((ep_dir / "poses").glob("*.npz"))[0]
    return np.load(first)["camera_intrinsics"].astype(np.float64)


def resize_nearest(depth: np.ndarray, hw) -> np.ndarray:
    h, w = depth.shape
    rows = np.minimum(((np.arange(hw[0]) + 0.5) * h / hw[0]).astype(int), h - 1)
    cols = np.minimum(((np.arange(hw[1]) + 0.5) * w / hw[1]).astype(int), w - 1)
    return depth[rows][:, cols]


def yaw_sign(R: np.ndarray) -> float:
    """Sign of rotation about the camera's vertical axis (OpenCV y points down)."""
    return float(np.sign(R[0, 2] - R[2, 0]))


def check_episode(ep_dir: Path, cache: dict) -> dict:
    n = len(cache["depth"])
    c2w = gt_camera_c2w(ep_dir)
    if len(c2w) != n:
        raise ValueError(f"{ep_dir.name}: {len(c2w)} poses but {n} teacher frames")
    R_gt, t_gt = G.relative_poses_from_trajectory(torch.from_numpy(c2w))
    d_gt, m_gt, moved = G.translation_to_direction_magnitude(t_gt, MIN_TRANSLATION_M)
    R_te = torch.from_numpy(cache["rel_rotation"][1:].astype(np.float64))
    d_te = torch.from_numpy(cache["rel_dir"][1:].astype(np.float64))

    # eps=1e-12: the default eps (for training gradients) puts a 0.08 deg floor on every angle
    rot_err = np.degrees(G.rotation_geodesic_angle(R_te, R_gt, eps=1e-12).numpy())
    dir_err = np.degrees(G.direction_angle(d_te, d_gt, eps=1e-12).numpy())[moved.numpy()]

    # 1 + 2: forward steps and turn signs, from A's actions.json
    fwd_dev, turn_total, turn_agree = [], 0, 0
    for a in load_actions(ep_dir / "actions.json"):
        i = int(a["source_frame"])
        name = str(a["action"]).lower()
        if "forward" in name and not a.get("blocked_movement", False):
            fwd_dev.append(float(np.abs(t_gt[i].numpy() - [0, 0, FORWARD_STEP_M]).max()))
        if "left" in name or "right" in name:
            turn_total += 1
            turn_agree += yaw_sign(R_te[i].numpy()) == yaw_sign(R_gt[i].numpy())

    # 5: depth
    absrel, delta1 = [], []
    hw = cache["depth"].shape[1:]
    depth_files = sorted((ep_dir / "depth").glob("*.npy"))
    for t, f in enumerate(depth_files):
        gt = resize_nearest(np.load(f).astype(np.float64), hw)
        te = cache["depth"][t].astype(np.float64)
        mask = (gt > 0) & np.isfinite(te) & (te > 0)
        if mask.sum() < 100:
            continue
        s = np.median(gt[mask]) / np.median(te[mask])
        pred = s * te[mask]
        absrel.append(float(np.mean(np.abs(pred - gt[mask]) / gt[mask])))
        delta1.append(float(np.mean(np.maximum(pred / gt[mask], gt[mask] / pred) < 1.25)))

    # 6: focal length
    K_true = G.resize_intrinsics(torch.from_numpy(gt_intrinsics(ep_dir)),
                                 tuple(np.load(depth_files[0]).shape), tuple(hw)).numpy()
    fx_ratio = float(np.median(cache["intrinsics"][:, 0, 0]) / K_true[0, 0])

    return {
        "frames": n,
        "rot_err_deg_median": float(np.median(rot_err)),
        "rot_err_deg_p90": float(np.percentile(rot_err, 90)),
        "dir_err_deg_median": float(np.median(dir_err)) if len(dir_err) else None,
        "dir_err_deg_p90": float(np.percentile(dir_err, 90)) if len(dir_err) else None,
        "moving_pairs": int(moved.sum()),
        "forward_steps": len(fwd_dev),
        "forward_max_dev_m": max(fwd_dev) if fwd_dev else None,
        "turns": turn_total,
        "turn_sign_agreement": turn_agree / turn_total if turn_total else None,
        "depth_absrel_median": float(np.median(absrel)) if absrel else None,
        "depth_delta1_median": float(np.median(delta1)) if delta1 else None,
        "fx_ratio_vggt_over_true": fx_ratio,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/teacher.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    episodes_dir = Path(cfg["data"]["episodes_dir"])
    output_dir = cfg["data"]["output_dir"]

    report = {}
    for cache_file in sorted(Path(output_dir).glob("episode_*.npz")):
        ep = cache_file.stem
        r = check_episode(episodes_dir / ep, TCH.load_episode_cache(output_dir, ep))
        report[ep] = r
        print(f"{ep}: rot {r['rot_err_deg_median']:.2f} deg | dir {r['dir_err_deg_median']} deg | "
              f"fwd dev {r['forward_max_dev_m']} m | turns ok {r['turn_sign_agreement']} | "
              f"AbsRel {r['depth_absrel_median']} | fx ratio {r['fx_ratio_vggt_over_true']:.3f}")
    if not report:
        sys.exit(f"No teacher cache found in {output_dir}. Run generate_teacher.py first.")

    def med(key):
        vals = [v[key] for v in report.values() if v[key] is not None]
        return float(np.median(vals)) if vals else None

    overall = {k: med(k) for k in ("rot_err_deg_median", "rot_err_deg_p90", "dir_err_deg_median",
                                   "dir_err_deg_p90", "depth_absrel_median", "depth_delta1_median",
                                   "fx_ratio_vggt_over_true", "turn_sign_agreement")}
    fwd = [v["forward_max_dev_m"] for v in report.values() if v["forward_max_dev_m"] is not None]
    overall["forward_max_dev_m"] = max(fwd) if fwd else None

    checks = {
        "habitat_conversion_ok (forward = +z 0.25 m)": overall["forward_max_dev_m"] is not None
        and overall["forward_max_dev_m"] < 0.02,
        "turn_signs_agree (>= 95%)": (overall["turn_sign_agreement"] or 0) >= 0.95,
        "rotation_ok (median < 3 deg)": (overall["rot_err_deg_median"] or 99) < 3.0,
        "direction_ok (median < 15 deg)": (overall["dir_err_deg_median"] or 99) < 15.0,
        "depth_ok (AbsRel < 0.15)": (overall["depth_absrel_median"] or 99) < 0.15,
    }
    print("\nOVERALL (median over episodes):")
    for k, v in overall.items():
        print(f"  {k}: {v}")
    print("\nCHECKS:")
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")

    out = Path(output_dir) / "check_report.json"
    out.write_text(json.dumps({"overall": overall, "checks": checks, "episodes": report}, indent=2))
    print(f"\nReport written to {out}")


if __name__ == "__main__":
    main()
