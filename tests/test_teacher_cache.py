import json
import numpy as np
import pytest

from preprocessing.teacher_cache import VGGTTeacherCache


def make_cache(path, episode_id="episode_000001", n=4):
    meta = {
        "episode_id": episode_id,
        "window": 8,
        "convention": "opencv_c2w; rel = inv(T[t-1]) @ T[t]",
        "depth_units": "vggt_native_scale",
    }
    np.savez_compressed(
        path,
        meta=np.asarray(json.dumps(meta)),
        depth=np.ones((n, 392, 518), dtype=np.float16),
        depth_conf=np.ones((n, 392, 518), dtype=np.float16),
        intrinsics=np.repeat(np.eye(3, dtype=np.float32)[None], n, axis=0),
        rel_rotation=np.repeat(np.eye(3, dtype=np.float32)[None], n, axis=0),
        rel_dir=np.zeros((n, 3), dtype=np.float32),
        rel_trans=np.zeros((n, 3), dtype=np.float32),
        pair_valid=np.array([False] + [True] * (n - 1)),
        window_start=np.zeros(n, dtype=np.int64),
        frame_indices=np.arange(n, dtype=np.int64),
    )


def test_teacher_cache_frame_alignment_and_pose_gate(tmp_path):
    make_cache(tmp_path / "episode_000001.npz")
    cache = VGGTTeacherCache(tmp_path)
    frame = cache.get_frame("episode_000001", "000002")
    assert frame["teacher_depth"].shape == (392, 518)
    assert frame["teacher_intrinsics"].shape == (3, 3)
    assert frame["teacher_pair_valid"] is True
    assert frame["teacher_pose_supervision_valid"] is False
    assert frame["teacher_frame_index"] == 2


def test_teacher_pose_supervision_requires_explicit_enable(tmp_path):
    make_cache(tmp_path / "episode_000001.npz")
    cache = VGGTTeacherCache(tmp_path, enable_pose_supervision=True)
    assert cache.get_frame("episode_000001", 1)["teacher_pose_supervision_valid"]


def test_teacher_cache_rejects_wrong_frame_indices(tmp_path):
    make_cache(tmp_path / "episode_000001.npz")
    path = tmp_path / "episode_000001.npz"
    with np.load(path, allow_pickle=False) as old:
        values = {k: old[k] for k in old.files}
    values["frame_indices"] = np.array([0, 1, 3, 4])
    np.savez_compressed(path, **values)
    with pytest.raises(ValueError, match="Non-contiguous"):
        VGGTTeacherCache(tmp_path).get_frame("episode_000001", 1)
