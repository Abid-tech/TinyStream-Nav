# TinyStream-Nav — Part C: Preprocessing and Dataset Pipeline

## Scope
Part C implements reusable RGB preprocessing, invalid-aware depth processing, geometric point-map generation, pose-label generation, temporal sequence loading, and validation. Teacher-cache integration and teacher/Habitat alignment are intentionally excluded because Part B is not complete.

## Implemented components

- `preprocessing/image_processor.py` — shared RGB preprocessing for training and inference. Accepts PIL images or uint8 NumPy HWC images; returns normalized float32 CHW tensors/arrays at 448×336.
- `preprocessing/inference_preprocessor.py` — inference wrapper calling the same `preprocess_rgb()` function used by the training dataset.
- `preprocessing/depth_processor.py` — invalid-aware depth resizing and 64×64 depth/mask generation. Invalid values are excluded from pooling; invalid outputs are zero with a separate validity mask.
- `preprocessing/geometry_processor.py` — depth-to-3D point-map conversion using camera intrinsics.
- `preprocessing/coordinate_transform.py` — camera/world and CV/Habitat coordinate conversion helpers.
- `preprocessing/dataset.py` — loads processed episode frames, masks, geometry, intrinsics, and available poses.
- `preprocessing/torch_dataset.py` — PyTorch frame dataset; uses shared RGB preprocessing.
- `preprocessing/temporal_dataset.py` — creates temporal windows and relative-pose labels; includes `temporal_collate_fn`.
- `preprocessing/validator.py`, `validate_temporal_dataset.py`, `validate_point_maps.py` — dataset, temporal, and point-map validation.
- `data/splits/episode_splits.json` — episode-level train/validation/test split (10/2/3 episodes).

## Data and shapes

Pilot dataset:
- 3 Habitat scenes
- 15 episodes
- 466 RGB frames
- 466 depth frames
- 466 pose files
- 451 action transitions

Preprocessing conventions:
- RGB output: `(3, 336, 448)`, `float32`, normalized to `[0, 1]`.
- Processed depth: 448×336.
- Compact depth and validity mask: 64×64.
- Geometry/point maps: generated from depth and camera intrinsics.
- Relative pose: source-frame-relative rotation, translation direction, and translation magnitude in meters.
- For near-zero translation, direction is undefined and its loss mask is disabled.
- Missing/invalid pose labels are masked rather than treated as valid targets.

## Validation results

Latest reported run:
- Dataset validator: valid; 15 episodes; 466 RGB, 466 depth, 466 pose files; 451 transitions; 0 errors; 0 warnings.
- Temporal validator: passed; 421 windows across 15 episodes; no errors.
- Point-map validator: passed; 466/466 maps valid; no errors.
- Pytest: 38 passed.

The dataset validator writes:
`outputs/metrics/part_c_validation_report.json`

## Run validation

From the repository root with the project virtual environment active:

```powershell
python preprocessing\validator.py
python -m preprocessing.validate_temporal_dataset
python preprocessing\validate_point_maps.py
pytest -q preprocessing
```

Verify shared training/inference RGB preprocessing:

```powershell
python -c "import numpy as np; from preprocessing.image_processor import preprocess_rgb; from preprocessing.inference_preprocessor import preprocess_rgb_for_inference; img=np.random.randint(0,256,(480,640,3),dtype=np.uint8); a=preprocess_rgb(img); b=preprocess_rgb_for_inference(img); print('Same output:', np.array_equal(a,b)); print('Shape:', a.shape); print('Dtype:', a.dtype)"
```

Expected: `Same output: True`, shape `(3, 336, 448)`, dtype `float32`.

## Remaining boundary / Part B dependency

Not included in this Part C completion:
- Teacher-cache loading or generation.
- Teacher/Habitat frame alignment validation.
- Any Part B-specific model or teacher integration.

These should be added only after Part B outputs and their data contract are available. Do not interpret their absence as a failed Part C test.

## Notes

- The reported dataset is an initial pilot collection, not the final full-scale research dataset.
- The split is episode-level to prevent frames from the same episode leaking across train/validation/test.
- Preserve unrelated working-tree modifications when committing Part C changes.
