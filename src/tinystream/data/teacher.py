"""VGGT teacher supervision (Phase 1, Part B).

For every frame t of an episode, VGGT sees ONLY frames max(0, t-W+1) .. t
(past-only window, W configurable). From that window we keep:

    depth[t]          VGGT depth of frame t (z-depth, VGGT's own scale)
    depth_conf[t]     VGGT confidence for that depth
    intrinsics[t]     VGGT-predicted K of frame t at the VGGT input resolution
    rel_rotation[t]   relative rotation of pair (t-1, t)   (index 0 = invalid)
    rel_dir[t]        unit translation direction of pair (t-1, t)
    rel_trans[t]      raw translation of pair (t-1, t) in VGGT units (NOT metres)
    pair_valid[t]     False for t = 0

Pair (t-1, t) is read from the SAME window that ends at t, so both frames were
seen together and no future frame is ever used.

Poses follow the project convention (common/contracts.py): OpenCV camera axes,
camera-to-world, T_rel = inv(T_w[t-1]) @ T_w[t]. VGGT's extrinsics are already
OpenCV world-to-camera, so only an inversion is needed.

The cache keeps VGGT's native resolution (518 x 392 for 640 x 480 input).
Resizing to the student resolution is the dataset loader's job (Part C), so
the cache stays valid if the team changes the student image size.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

from tinystream.common import geometry as G

# predict_fn(images [S, 3, H, W]) -> dict with
#   extrinsic [S, 3, 4] (world-to-camera, OpenCV, world = first frame of window)
#   intrinsic [S, 3, 3], depth [S, H, W], depth_conf [S, H, W]
PredictFn = Callable[[torch.Tensor], Dict[str, torch.Tensor]]

CACHE_FORMAT_VERSION = "1"


def window_bounds(t: int, window: int) -> tuple:
    """Slice [start, end) of the past-only window that ends at frame t."""
    if window < 1:
        raise ValueError("window must be >= 1")
    return max(0, t - window + 1), t + 1


def run_teacher_on_episode(images: torch.Tensor, predict_fn: PredictFn, window: int,
                           log_every: int = 0) -> Dict[str, np.ndarray]:
    """Run the past-only teacher over one episode. images: [N, 3, H, W] (CPU is fine)."""
    n = images.shape[0]
    out: Dict[str, List] = {k: [] for k in
                            ("depth", "depth_conf", "intrinsics", "rel_rotation",
                             "rel_dir", "rel_trans", "pair_valid", "window_start")}
    seconds = []
    for t in range(n):
        start, end = window_bounds(t, window)
        tic = time.perf_counter()
        pred = predict_fn(images[start:end])
        seconds.append(time.perf_counter() - tic)

        if pred["extrinsic"].shape[0] != end - start:
            raise RuntimeError(f"teacher returned {pred['extrinsic'].shape[0]} frames, "
                               f"expected {end - start}")

        out["depth"].append(pred["depth"][-1].float().cpu().numpy())
        out["depth_conf"].append(pred["depth_conf"][-1].float().cpu().numpy())
        out["intrinsics"].append(pred["intrinsic"][-1].double().cpu().numpy())
        out["window_start"].append(start)

        if t == 0:
            out["rel_rotation"].append(np.eye(3))
            out["rel_dir"].append(np.zeros(3))
            out["rel_trans"].append(np.zeros(3))
            out["pair_valid"].append(False)
        else:
            c2w = G.vggt_extrinsic_to_c2w(pred["extrinsic"][-2:].double().cpu())
            R, tr = G.split_pose(G.relative_pose(c2w[0], c2w[1]))
            # VGGT units are arbitrary, so no metre threshold here; GT dir_mask decides.
            d, _, _ = G.translation_to_direction_magnitude(tr, min_translation=1e-12)
            out["rel_rotation"].append(R.numpy())
            out["rel_dir"].append(d.numpy())
            out["rel_trans"].append(tr.numpy())
            out["pair_valid"].append(True)

        if log_every and (t + 1) % log_every == 0:
            print(f"    frame {t + 1}/{n}  ({seconds[-1]:.2f} s/window)")

    return {
        "depth": np.stack(out["depth"]).astype(np.float16),
        "depth_conf": np.stack(out["depth_conf"]).astype(np.float16),
        "intrinsics": np.stack(out["intrinsics"]).astype(np.float32),
        "rel_rotation": np.stack(out["rel_rotation"]).astype(np.float32),
        "rel_dir": np.stack(out["rel_dir"]).astype(np.float32),
        "rel_trans": np.stack(out["rel_trans"]).astype(np.float32),
        "pair_valid": np.array(out["pair_valid"], dtype=bool),
        "window_start": np.array(out["window_start"], dtype=np.int64),
        "frame_indices": np.arange(n, dtype=np.int64),
        "seconds_per_window": np.array(seconds, dtype=np.float32),
    }


# ---------------------------------------------------------------------------
# Real VGGT model
# ---------------------------------------------------------------------------

class VGGTTeacher:
    """Wraps pretrained VGGT as a PredictFn. Imports vggt lazily so tests run without it."""

    def __init__(self, checkpoint: str = "facebook/VGGT-1B", device: str = "cuda",
                 dtype: str = "auto"):
        from vggt.models.vggt import VGGT
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        self._to_extri_intri = pose_encoding_to_extri_intri
        self.device = torch.device(device)
        self.checkpoint = checkpoint

        if checkpoint.endswith((".pt", ".pth")):
            model = VGGT()
            state = torch.load(checkpoint, map_location="cpu")
            model.load_state_dict(state)
        else:
            model = VGGT.from_pretrained(checkpoint)
        self.model = model.to(self.device).eval()

        if dtype == "auto":
            if self.device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8:
                self.dtype = torch.bfloat16
            elif self.device.type == "cuda":
                self.dtype = torch.float16
            else:
                self.dtype = torch.float32
        else:
            self.dtype = getattr(torch, dtype)

    @torch.no_grad()
    def __call__(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        images = images.to(self.device)
        with torch.autocast(device_type=self.device.type, dtype=self.dtype,
                            enabled=self.dtype != torch.float32):
            preds = self.model(images[None])
        extrinsic, intrinsic = self._to_extri_intri(preds["pose_enc"].float(), images.shape[-2:])
        return {
            "extrinsic": extrinsic[0].float(),
            "intrinsic": intrinsic[0].float(),
            "depth": preds["depth"][0, ..., 0].float(),
            "depth_conf": preds["depth_conf"][0].float(),
        }


def load_episode_images(rgb_paths: Sequence[str]) -> torch.Tensor:
    """VGGT's official preprocessing: width 518, height scaled and rounded to a multiple of 14."""
    from vggt.utils.load_fn import load_and_preprocess_images
    return load_and_preprocess_images(list(rgb_paths))


# ---------------------------------------------------------------------------
# Cache I/O
# ---------------------------------------------------------------------------

@dataclass
class TeacherRunInfo:
    checkpoint: str
    window: int
    dtype: str
    input_hw: tuple
    preprocessing: str = "vggt.utils.load_fn.load_and_preprocess_images(mode='crop')"
    convention: str = "opencv_c2w; rel = inv(T[t-1]) @ T[t]; index t = pair (t-1, t)"
    depth_units: str = "vggt_native_scale"
    cache_format_version: str = CACHE_FORMAT_VERSION


def episode_cache_path(output_dir: str, episode_id: str) -> Path:
    return Path(output_dir) / f"{episode_id}.npz"


def is_cached(output_dir: str, episode_id: str) -> bool:
    return episode_cache_path(output_dir, episode_id).exists()


def save_episode_cache(output_dir: str, episode_id: str, result: Dict[str, np.ndarray],
                       info: TeacherRunInfo) -> Path:
    """Atomic write: a crash never leaves a half-written file that looks complete."""
    path = episode_cache_path(output_dir, episode_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    meta = dict(asdict(info), episode_id=episode_id, num_frames=int(len(result["depth"])))
    with open(tmp, "wb") as f:
        np.savez_compressed(f, meta=np.array(json.dumps(meta)), **result)
    os.replace(tmp, path)
    return path


def load_episode_cache(output_dir: str, episode_id: str) -> Dict:
    with np.load(episode_cache_path(output_dir, episode_id)) as z:
        data = {k: z[k] for k in z.files if k != "meta"}
        data["meta"] = json.loads(str(z["meta"]))
    return data
