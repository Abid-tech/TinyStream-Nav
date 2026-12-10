# Phase 1 Part B: VGGT teacher cache

Code: `src/tinystream/data/teacher.py`, `scripts/generate_teacher.py`, `scripts/check_teacher.py`,
`configs/teacher.yaml`, `tests/test_teacher.py`. Colab: `notebooks/phase1b_vggt_teacher_colab.ipynb`.

## How labels are made

For frame t, VGGT sees only frames `max(0, t-W+1) .. t` (past-only window, W in `configs/teacher.yaml`).
From that window we keep the outputs for frame t and for the pair (t-1, t). No future frame is ever used.

Input preprocessing is VGGT's own `load_and_preprocess_images`: 640 x 480 PNG → **518 x 392** (width 518,
height rounded to a multiple of 14, no crop).

## Cache format (one file per episode)

`<output_dir>/episode_XXXXXX.npz`, N = number of frames in the episode.

| Key | Shape | Type | Meaning |
| --- | --- | --- | --- |
| `depth` | [N, 392, 518] | float16 | VGGT z-depth of frame t, **VGGT's own scale (not metres)** |
| `depth_conf` | [N, 392, 518] | float16 | VGGT depth confidence |
| `intrinsics` | [N, 3, 3] | float32 | VGGT-predicted K at 518 x 392 |
| `rel_rotation` | [N, 3, 3] | float32 | relative rotation of pair (t-1, t); index 0 = identity, invalid |
| `rel_dir` | [N, 3] | float32 | unit translation direction of pair (t-1, t) |
| `rel_trans` | [N, 3] | float32 | raw translation in VGGT units, do not use as metres |
| `pair_valid` | [N] | bool | False at t = 0 |
| `window_start` | [N] | int64 | first frame of the window used for frame t |
| `frame_indices` | [N] | int64 | 0 .. N-1 |
| `seconds_per_window` | [N] | float32 | timing |
| `meta` | () | JSON string | checkpoint, W, dtype, input size, convention, format version |

Load with `tinystream.data.teacher.load_episode_cache(output_dir, episode_id)`.

## Conventions

Same as `docs/conventions.md`: OpenCV camera axes, camera-to-world, `T_rel = inv(T[t-1]) @ T[t]`.
Index t in the cache = pair (t-1, t). For a training sequence of frames s .. s+T-1, the contract's
`teacher_rotation` [T-1, 3, 3] is `rel_rotation[s+1 : s+T]`, and the same holds for `rel_dir`.

## Notes for Part C (dataset loader)

- Resize `depth`, `depth_conf` to the student depth grid with a masked method (not plain bilinear
  across invalid pixels). `teacher_depth_mask` = finite and > 0.
- Teacher depth scale differs window to window, so align it per image in the loss (contract rule).
- Use GT `dir_mask` for teacher direction too: on rotation-only steps the teacher direction is noise.
- Teacher rotation/direction for a sequence that does not start at frame 0 still come from windows
  ending at each frame, so they are valid for every pair inside the sequence.

## Verification results

Fill in from `check_report.json` after running on the sample:

| Check | Result |
| --- | --- |
| Habitat conversion (forward = +z 0.25 m) | |
| Turn sign agreement | |
| Rotation error, median / p90 (deg) | |
| Direction error, median / p90 (deg) | |
| Depth AbsRel / delta<1.25 (median-aligned) | |
| VGGT fx / true fx | |
| Time per frame, GPU, W | |
