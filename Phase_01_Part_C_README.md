# TinyStream-Nav --- Phase 1, Part C

**Project:** Development of a Lightweight, Streaming Geometry Model for
GPS-Denied Robot Navigation\
**Component:** Habitat data preprocessing, geometric supervision, and
temporal dataset pipeline\
**Branch:** `feature/phase1-part-c-preprocessing`

## Overview

Part C converts the collected Habitat episodes into validated
training-ready data. It provides consistent RGB preprocessing,
invalid-aware depth processing, camera/world geometry utilities,
ground-truth relative-pose labels, temporal sequence sampling, and
integration of cached VGGT teacher outputs.

The pipeline keeps episode boundaries and split assignments intact,
exposes validity masks for supervision, and provides validation commands
for the processed dataset and its supporting data.

## Part C checklist

  --------------------------------------------------------------------------------
  Requirement                         Implementation
  ----------------------------------- --------------------------------------------
  Shared RGB preprocessing            `preprocess_rgb()` in
                                      `preprocessing/image_processor.py` is reused
                                      by the inference wrapper in
                                      `preprocessing/inference_preprocessor.py`.
                                      It resizes RGB frames to the configured
                                      input size and converts image values to
                                      `float32` in `[0, 1]`.

  Invalid-aware depth preprocessing   `preprocessing/depth_processor.py` produces
                                      64×64 depth maps using invalid-aware
                                      pooling. Invalid samples are excluded rather
                                      than interpolated across holes; invalid
                                      output cells are zero and represented
                                      separately by `depth_mask`.

  Ground-truth pose labels            Relative rotation, translation direction,
                                      translation magnitude in meters, and
                                      `pose_mask` are generated for temporal
                                      supervision.

  Rotation-only steps                 When relative translation magnitude is
                                      approximately zero, translation direction is
                                      undefined. The direction-supervision mask is
                                      disabled for that pair.

  Temporal PyTorch dataset            `preprocessing/temporal_dataset.py` builds
                                      sequences with `T=3` context frames and a
                                      next-frame target. Samples combine processed
                                      Habitat data, pose labels, masks, and
                                      teacher-cache fields in the dataset
                                      contract. `temporal_collate_fn` batches
                                      samples for PyTorch DataLoader use.

  Validation                          Dataset, temporal-window, point-map, and
                                      teacher-cache validators check data
                                      integrity, expected structures, finite
                                      values/ranges, frame indexing, and split
                                      assignments. Relative-pose chaining has also
                                      been checked against the absolute
                                      trajectory.
  --------------------------------------------------------------------------------

## Pipeline

1.  Read episode manifests, RGB/depth frames, poses, actions, camera
    intrinsics, and episode split assignments.
2.  Preprocess RGB with the shared training/inference function.
3.  Downsample depth to 64×64 while preserving invalid-pixel information
    through `depth_mask`.
4.  Convert valid depth pixels to camera-frame 3D point maps using
    camera intrinsics.
5.  Apply coordinate conversion utilities where camera/world or
    Habitat/CV conventions require it.
6.  Derive relative pose labels between consecutive frames, including
    rotation, translation direction, translation magnitude, and masks.
7.  Construct temporal windows with three context frames and a
    next-frame target.
8.  Attach the teacher-cache data associated with the target frame and
    collate samples for batching.
9.  Run the validation scripts and automated tests.

## Dataset snapshot

The current pilot dataset contains:

  Item                                   Count
  -------------------------------- -----------
  Habitat episodes                          15
  RGB frames                               466
  Depth frames                             466
  Pose files                               466
  Action transitions                       451
  Temporal windows                         421
  Valid point maps                   466 / 466
  Teacher-cache episodes checked            15
  Teacher-cache frames checked             466

### Episode splits

The split assignment is stored in `data/splits/episode_splits.json` and
is applied at the episode level.

  Split          Episodes    Frames
  ------------ ---------- ---------
  Train                10       316
  Validation            2        74
  Test                  3        76
  **Total**        **15**   **466**

These are episode-level splits. The same Habitat scenes may appear in
more than one split; therefore, this split does not establish
scene-level generalization.

## Teacher-cache integration

Teacher outputs are loaded from the cache under
`data/teacher/vggt1b_w8/` and associated with Habitat frames through
episode and frame indices. The loader validates the expected frame-index
mapping, and the temporal integration tests check that the teacher
target index matches the temporal target frame.

The cache validation confirms coverage and index-level alignment for all
466 frames. This is not, by itself, proof of semantic image-to-teacher
correspondence or coordinate calibration.

**Calibration status:** `NOT_APPROVED`\
**Teacher pose supervision:** disabled by default until coordinate
calibration is approved.

## Main implementation files

  ----------------------------------------------------------------------------------
  File                                           Responsibility
  ---------------------------------------------- -----------------------------------
  `preprocessing/image_processor.py`             Shared RGB preprocessing

  `preprocessing/inference_preprocessor.py`      Inference wrapper using shared RGB
                                                 preprocessing

  `preprocessing/depth_processor.py`             Invalid-aware 64×64 depth
                                                 processing and validity mask

  `preprocessing/geometry_processor.py`          Depth-to-3D point-map generation

  `preprocessing/coordinate_transform.py`        Coordinate-frame conversions

  `preprocessing/dataset.py`                     Episode/frame loading and split
                                                 assignment

  `preprocessing/torch_dataset.py`               PyTorch frame dataset

  `preprocessing/temporal_dataset.py`            Temporal windows, pose labels,
                                                 teacher integration, and collate
                                                 function

  `preprocessing/teacher_cache.py`               Teacher-cache loading and
                                                 frame-index checks

  `preprocessing/validator.py`                   Dataset integrity validation

  `preprocessing/validate_temporal_dataset.py`   Temporal dataset validation

  `preprocessing/validate_point_maps.py`         Point-map validation

  `preprocessing/validate_teacher_cache.py`      Teacher-cache coverage and
                                                 alignment validation
  ----------------------------------------------------------------------------------

## Running validation

Run these commands from the repository root with the project virtual
environment activated:

``` powershell
python preprocessing\validator.py
python -m preprocessing.validate_temporal_dataset
python preprocessing\validate_point_maps.py
python -m preprocessing.validate_teacher_cache --dataset-root . --cache-root data/teacher/vggt1b_w8
python -m pytest -q
```

### Latest recorded validation results

  -----------------------------------------------------------------------
  Check                               Result
  ----------------------------------- -----------------------------------
  Dataset validator                   Valid; 15 episodes, 466 RGB frames,
                                      466 depth frames, 466 pose files,
                                      451 action transitions; 0 errors
                                      and 0 warnings

  Temporal validator                  Passed; 421 windows across 15
                                      episodes

  Point-map validator                 Passed; 466 maps, all 466 valid

  Teacher-cache validator             Valid; 15 episodes and 466 frames
                                      checked; no errors

  Automated tests                     **42 passed**
  -----------------------------------------------------------------------

The test suite was run with `python -m pytest -q` and completed
successfully (`42 passed`). Validation results describe the current
pilot dataset and the recorded run; rerun the commands after changing
code or data.

## Data and output locations

-   `data/manifests/sample_manifest.json` --- episode and sample
    manifest.
-   `data/splits/episode_splits.json` --- train/validation/test episode
    assignments.
-   `data/teacher/vggt1b_w8/` --- teacher-cache files.
-   `outputs/metrics/part_c_validation_report.json` --- dataset
    validation report.
-   `tests/` and preprocessing test modules --- automated tests.

Generated outputs and cache files should remain separate from source
code and should not be committed unless the repository explicitly
requires them.

## Scope and known limitations

-   The current dataset is an initial pilot collection, not a final
    large-scale research dataset.
-   Splits are episode-level, not scene-disjoint.
-   Teacher-cache coverage and frame-index checks pass, but coordinate
    calibration is not approved.
-   Teacher pose supervision remains disabled by default pending
    calibration.
-   A successful validation run establishes the checks implemented by
    the validators; it does not establish model accuracy or downstream
    navigation performance.

## Completion summary

The Part C preprocessing and temporal data pipeline is implemented and
its recorded validation run passed. The current automated test suite
reports **42 passing tests**. The dataset, temporal windows, point maps,
teacher-cache coverage, and episode split loading have all been checked
using the commands above.
