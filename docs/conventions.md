# TinyStream-Nav conventions (contract v0.1.0)

Owner: Member A. Source of truth: `src/tinystream/common/contracts.py`.
Every member signs off on this page before Phase 1 starts. To change it, open a PR that edits
`contracts.py`, bumps `CONTRACT_VERSION`, and is approved by all three members.

## Sizes

| Item | Value | Note |
| --- | --- | --- |
| RGB input | 224 x 224 | Changed from the spec's 256: DINOv2 patches are 14 px and 256 is not divisible by 14. 224 gives 16 x 16 = 256 tokens. |
| Depth maps | 64 x 64 | GT, teacher and prediction |
| Memory | K = 64 tokens, D = 256 | Starting values, tune after profiling |
| Rotation-only threshold | 0.01 m | Below this, translation direction is undefined |

## Coordinates

| Question | Answer |
| --- | --- |
| Camera axes | OpenCV: x right, y down, z forward (same as VGGT) |
| Absolute pose type | Camera-to-world 4x4, `p_world = R @ p_cam + t` |
| World frame | Habitat world, y up, metres (never seen by the model) |
| Relative pose of pair (t-1, t) | `T_rel = inv(T_w[t-1]) @ T_w[t]`: motion from t-1 to t, expressed in camera t-1 |
| Example: 0.25 m forward step | rotation = I, translation = [0, 0, 0.25] |
| Example: 90 deg left turn | a point 1 m ahead before the turn is at [1, 0, 0] (to the right) after it |
| Units | metres and radians |
| Camera vs robot | Camera rigidly mounted, same yaw, raised by sensor height; use the Habitat *sensor* state for camera poses |
| Habitat conversion | `geometry.habitat_camera_pose_to_c2w(position, quat_wxyz)` (flips OpenGL to OpenCV) |
| VGGT conversion | `geometry.vggt_extrinsic_to_c2w(extrinsic)` (VGGT gives world-to-camera). VGGT translation scale is arbitrary, so only its rotation and translation **direction** are used |

## Depth

- Depth is **z-depth** (along the optical axis), not ray length.
- Habitat depth and model depth are in metres. Teacher depth stays in VGGT's own scale and is aligned per image inside the loss.
- Invalid pixels are set to 0 **and** marked False in the mask. Losses must use the mask, never the 0 value.
- RGB is stored as float32 in [0, 1]. ImageNet normalization happens inside the encoder, so training and inference cannot drift apart.

## Indexing

- One sample = T consecutive frames from **one** episode.
- Pose labels have T-1 entries; label i describes frames (i, i+1).
- Model pose output at time t describes (t-1, t), so `outputs["rotation"][:, 1:]` lines up with `sample["gt_rotation"]`.
- `pose_valid` is False on the first frame of an episode.
- `dir_mask` is False for rotation-only pairs; direction losses and direction metrics skip them.
- After batching, every tensor gains a leading B dim: `[B, T, ...]`.

## Additions to the original spec

| Added | Why |
| --- | --- |
| `dir_mask` [T-1] | Turn actions have zero translation, so direction is undefined |
| `teacher_depth_conf` [T, 1, 64, 64] | Confidence weighting for distillation (1 when unavailable) |
| `pose_valid` [B] in model output | Marks the first frame, which has no previous frame |
| `meta` dict in each sample | Episode, scene, split, teacher checkpoint and window, resolutions |

## Rules for everyone

1. Use `tinystream.common.geometry` for all pose math. Do not write your own relative-pose code.
2. Call `contracts.validate_sample` / `validate_step_output` / `validate_sequence_output` in your module's tests.
3. Use `contracts.random_sample()` and `contracts.random_step_output()` as fake data until the real modules exist.
