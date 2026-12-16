import json
import numpy as np
from PIL import Image
from preprocessing.temporal_dataset import TinyStreamTemporalDataset


def test_teacher_cache_integrates_with_temporal_target_frame(tmp_path):
    episode = "episode_000001"
    processed = tmp_path / "data" / "processed"
    raw = tmp_path / "data" / "raw" / "episodes" / episode
    for modality in ("rgb", "depth", "masks", "geometry"):
        (processed / modality / episode).mkdir(parents=True, exist_ok=True)
    (raw / "poses").mkdir(parents=True, exist_ok=True)

    K = np.array([[320, 0, 320], [0, 320, 240], [0, 0, 1]], np.float32)
    pose = np.eye(4, dtype=np.float32)
    for i in range(4):
        frame = f"{i:06d}"
        Image.fromarray(np.zeros((336, 448, 3), dtype=np.uint8)).save(
            processed / "rgb" / episode / f"{frame}.png"
        )
        np.save(processed / "depth" / episode / f"{frame}.npy",
                np.ones((336, 448), dtype=np.float32))
        np.save(processed / "masks" / episode / f"{frame}_mask.npy",
                np.full((336, 448), 255, dtype=np.uint8))
        np.save(processed / "geometry" / episode / f"{frame}.npy",
                np.ones((336, 448, 3), dtype=np.float32))
        np.savez(raw / "poses" / f"{frame}.npz",
                 camera_intrinsics=K, camera_pose=pose)

    cache_root = tmp_path / "data" / "teacher" / "vggt1b_w8"
    cache_root.mkdir(parents=True)
    n = 4
    meta = {"episode_id": episode, "window": 8}
    np.savez_compressed(
        cache_root / f"{episode}.npz",
        meta=np.asarray(json.dumps(meta)),
        depth=np.ones((n, 392, 518), dtype=np.float16),
        depth_conf=np.ones((n, 392, 518), dtype=np.float16),
        intrinsics=np.repeat(np.eye(3, dtype=np.float32)[None], n, axis=0),
        rel_rotation=np.repeat(np.eye(3, dtype=np.float32)[None], n, axis=0),
        rel_dir=np.zeros((n, 3), dtype=np.float32),
        rel_trans=np.zeros((n, 3), dtype=np.float32),
        pair_valid=np.array([False, True, True, True]),
        window_start=np.zeros(n, dtype=np.int64),
        frame_indices=np.arange(n, dtype=np.int64),
    )

    dataset = TinyStreamTemporalDataset(
        dataset_root=tmp_path,
        sequence_length=3,
        teacher_cache_dir=cache_root,
    )
    sample = dataset[0]
    assert sample["teacher_depth"].shape == (1, 392, 518)
    assert sample["teacher_frame_index"].item() == 3
    assert sample["teacher_pair_valid"].item() is True
    assert sample["teacher_pose_supervision_valid"].item() is False
