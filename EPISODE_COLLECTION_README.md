# TinyStream-Nav episode collection update

## Files in this bundle

- `data/collector.py`: tested RGB-D capture primitive with robot pose, camera pose,
  and camera intrinsics saved in each frame's NPZ file.
- `data/episode_collector.py`: collects five successful expert navigation episodes
  per configured scene and writes the episode folders and JSON manifest.
- `configs/collector.yaml`: configures the three local Habitat scenes and 15-episode
  target.

`configs/dataset.yaml` and `configs/teacher.yaml` are not included and are not changed.

## Apply

From the TinyStream-Nav repository root, extract this archive while preserving its
folder structure, allowing the three included files to replace their matching paths.

## Validate syntax

```bash
python -m py_compile data/collector.py data/episode_collector.py
```

## Run

Run inside the Habitat-enabled conda environment, from the repository root:

```bash
python -m data.episode_collector --config configs/collector.yaml
```

The collector writes:

```text
data/raw/episodes/
  episode_000001/
    rgb/       # 000000.png, 000001.png, ...
    depth/     # 000000.npy, 000001.npy, ...
    poses/     # 000000.npz, 000001.npz, ...
    actions.json
    metadata.json
  ...
data/manifests/sample_manifest.json
```

Each episode contains an initial frame plus one frame after every executed expert
action. `actions.json` explicitly maps action i from frame i to frame i+1.

The runner resumes from entries already recorded in the manifest. Do not manually
delete only the manifest or only episode directories; keep them consistent.

## Important split note

The manifest records `split: null` and marks split assignment as pending. With only
three scene groups, an exact 80/10/10 scene-level split cannot be represented. Do not
split individual frames from the same scene across train/validation/test. Add more
scenes before finalizing the scene-level split.

## Runtime notes

The existing WSL/Mesa configuration is retained (`gpu_device_id = -1`). The runner
requires Habitat-Sim, NumPy, NumPy-Quaternion, PyYAML, Pillow, and Magnum in the
active environment. It uses the already-present `.navmesh` files beside the GLBs.


## Coordinate systems and camera poses

### Raw Habitat pose representation

The collector saves robot and camera poses as 4x4 homogeneous
transformation matrices in each frame's NPZ file.

Both matrices use the world-from-local convention:

- `robot_pose`: world-from-robot transformation.
- `camera_pose`: world-from-camera transformation.

Each matrix has the form:

```text
[R  t]
[0  1]
```

Here, R is a 3x3 rotation matrix and t is a 3D translation
vector expressed in meters.

The matrices are constructed directly from Habitat-Sim agent and
RGB sensor states. Raw poses retain Habitat's coordinate convention.

### Camera mounting

The RGB camera is mounted 1.5 meters above the robot origin,
along the robot's local Y-axis, with no relative rotation.

The relative camera mounting transform is:

```text
[1  0  0  0.0]
[0  1  0  1.5]
[0  0  1  0.0]
[0  0  0  1.0]
```

This transform was verified across all 17 frames of the smoke-test
episode. The maximum observed translation and rotation-matrix
variations were effectively zero.

The relative transform is calculated as:

```text
T_robot_from_camera =
    inverse(T_world_from_robot) @ T_world_from_camera
```

### Camera intrinsics

For the current 640x480 RGB-D configuration and 90-degree
horizontal field of view, the saved camera intrinsic matrix is:

```text
[320    0  320]
[  0  320  240]
[  0    0    1]
```

The RGB and depth images are synchronized and use the same resolution.

### VGGT coordinate conversion

The raw Habitat poses must not be assumed to use the same camera-axis
or pose-direction convention as VGGT.

Before using Habitat poses as geometric teacher labels, the teacher
pipeline must explicitly verify and handle:

- Camera-axis direction differences.
- Camera-to-world versus world-to-camera pose direction.
- Rotation and translation conversion.
- Consistent units and coordinate-frame conventions.

Keep the original Habitat pose matrices unchanged. Apply any required
conversion in the teacher-generation or preprocessing pipeline.

The exact Habitat-to-VGGT conversion remains to be verified.
