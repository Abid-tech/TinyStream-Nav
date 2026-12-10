"""Validated reader for cached VGGT teacher outputs.

Teacher depth remains in VGGT-native scale and teacher intrinsics remain in
VGGT crop coordinates. They are deliberately kept separate from Habitat
metric depth/intrinsics until calibration is established.
"""
from pathlib import Path
import json
import numpy as np


_REQUIRED_KEYS = {
    "depth", "depth_conf", "intrinsics", "rel_rotation", "rel_dir",
    "rel_trans", "pair_valid", "window_start", "frame_indices",
}


class VGGTTeacherCache:
    def __init__(self, cache_root, expected_window=8,
                 enable_pose_supervision=False):
        self.cache_root = Path(cache_root)
        self.expected_window = expected_window
        self.enable_pose_supervision = bool(enable_pose_supervision)
        self._cache = {}

    def episode_path(self, episode_id):
        return self.cache_root / f"{episode_id}.npz"

    def has_episode(self, episode_id):
        return self.episode_path(episode_id).is_file()

    def _load_episode(self, episode_id):
        if episode_id in self._cache:
            return self._cache[episode_id]
        path = self.episode_path(episode_id)
        if not path.is_file():
            raise FileNotFoundError(f"VGGT cache missing: {path}")
        try:
            with np.load(path, allow_pickle=False) as archive:
                missing = _REQUIRED_KEYS.difference(archive.files)
                if missing:
                    raise ValueError(f"VGGT cache {path} missing keys: {sorted(missing)}")
                data = {key: archive[key].copy() for key in archive.files}
        except (OSError, ValueError, EOFError) as exc:
            raise ValueError(f"Could not read VGGT cache: {path}") from exc

        meta_raw = data.get("meta")
        if meta_raw is not None:
            try:
                meta = json.loads(str(meta_raw.item()))
            except (ValueError, AttributeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid VGGT metadata in {path}") from exc
            if meta.get("episode_id") != episode_id:
                raise ValueError(f"Episode ID mismatch in VGGT cache: {path}")
            if int(meta.get("window", -1)) != self.expected_window:
                raise ValueError(
                    f"Expected VGGT window {self.expected_window}, "
                    f"got {meta.get('window')} in {path}"
                )
            data["_meta"] = meta

        n = len(data["frame_indices"])
        if n == 0:
            raise ValueError(f"Empty VGGT cache: {path}")
        expected_shapes = {
            "depth": (n, 392, 518),
            "depth_conf": (n, 392, 518),
            "intrinsics": (n, 3, 3),
            "rel_rotation": (n, 3, 3),
            "rel_dir": (n, 3),
            "rel_trans": (n, 3),
            "pair_valid": (n,),
            "window_start": (n,),
        }
        for key, shape in expected_shapes.items():
            if data[key].shape != shape:
                raise ValueError(
                    f"Unexpected {key} shape in {path}: "
                    f"{data[key].shape}, expected {shape}"
                )
        if not np.array_equal(data["frame_indices"], np.arange(n)):
            raise ValueError(f"Non-contiguous frame indices in {path}")
        for key in ("depth", "depth_conf", "intrinsics",
                    "rel_rotation", "rel_dir", "rel_trans"):
            if not np.isfinite(data[key]).all():
                raise ValueError(f"Non-finite {key} values in {path}")
        self._cache[episode_id] = data
        return data

    def get_frame(self, episode_id, frame_id):
        """Return teacher outputs aligned to one RGB frame index."""
        data = self._load_episode(episode_id)
        try:
            i = int(frame_id)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Non-numeric frame ID: {frame_id}") from exc
        if i < 0 or i >= len(data["frame_indices"]) or data["frame_indices"][i] != i:
            raise IndexError(f"Teacher frame {episode_id}/{frame_id} is unavailable")
        return {
            "teacher_depth": data["depth"][i].astype(np.float32),
            "teacher_depth_conf": data["depth_conf"][i].astype(np.float32),
            "teacher_intrinsics": data["intrinsics"][i].astype(np.float32),
            "teacher_rel_rotation": data["rel_rotation"][i].astype(np.float32),
            "teacher_rel_direction": data["rel_dir"][i].astype(np.float32),
            "teacher_rel_translation": data["rel_trans"][i].astype(np.float32),
            "teacher_pair_valid": bool(data["pair_valid"][i]),
            "teacher_frame_index": int(data["frame_indices"][i]),
            "teacher_window_start": int(data["window_start"][i]),
            # Part B's report did not pass Habitat conversion. Keep this
            # separate from the Part C Habitat pose labels by default.
            "teacher_pose_supervision_valid": bool(
                self.enable_pose_supervision and data["pair_valid"][i]
            ),
        }
