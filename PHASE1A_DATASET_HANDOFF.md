# TinyStream-Nav — Phase 1A Dataset Handoff

## Purpose

This document describes the Phase 1A dataset delivery for the TinyStream-Nav project.

The delivery contains two distinct datasets:
1. HM3D v0.2 geometry collection: rendered RGB-D observations, poses, navigation metadata, and collected expert navigation actions.
2. HM3D v0.2 PointNav episode definitions: start states, goals, and episode metadata generated per scene.

These datasets serve different purposes and must not be treated as interchangeable.

## 1. Dataset inventory

### 1.1 Geometry collection

| Split | Scenes | Episodes | RGB-D frames | Expert actions | Local source |
|---|---:|---:|---:|---:|---|
| Training | 95 | 475 | 22,162 | 21,687 | `data/raw/hm3d_train_geometry/episodes/` |
| Validation holdout | 5 | 25 | 1,373 | 1,348 | `data/raw/hm3d_train_holdout/episodes/` |
| Testing | 90 | 450 | 21,101 | 20,651 | `data/raw/hm3d_val_geometry/episodes/` |
| **Total** | **190** | **950** | **44,636** | **43,686** | |

Geometry manifests:
- `data/manifests/hm3d_train_geometry/manifest.json`
- `data/manifests/hm3d_train_holdout/manifest.json`
- `data/manifests/hm3d_val_geometry/manifest.json`

Reported local storage:
- Geometry training episodes: approximately 31 GB.
- Geometry validation-holdout episodes: approximately 1.9 GB.
- Geometry testing episodes: approximately 30 GB.
- Total geometry episode data: approximately 62.9 GB.

### 1.2 PointNav episode definitions

| Split | Scenes | Episodes per scene | Total episodes |
|---|---:|---:|---:|
| Training | 95 | 1,000 | 95,000 |
| Validation | 5 | 50 | 250 |
| Testing | 90 | 50 | 4,500 |
| Development excluded | 10 | 0 | 0 |
| **Total** | **200 assigned scenes** | | **99,750 generated episodes** |

Local source:
`data/generated/pointnav/phase1a/`

PointNav manifests:
- `data/generated/pointnav/phase1a/manifests/generation_manifest.json`
- `data/generated/pointnav/phase1a/manifests/dataset_summary.json`

The PointNav files contain episode definitions only. Shortest-path trajectory generation was disabled. They do not contain expert action sequences or RGB-D observations.

## 2. Scene split policy

Scene assignments are defined in:

`data/manifests/hm3d_scene_splits.json`

The four assignment groups are:
- `geometry_train`: 95 HM3D v0.2 train scenes.
- `geometry_validation_holdout`: 5 different HM3D v0.2 train scenes.
- `geometry_test`: 90 HM3D v0.2 official validation scenes, excluding the 10 Minival development scenes.
- `development_excluded`: 10 Minival scenes.

The generation and audit outputs reported that all 190 production scenes were covered and that no scene was assigned to more than one production split.

**Test-set handling:** Keep the geometry and PointNav test splits untouched until final evaluation. Do not use test data for training, hyperparameter tuning, or model selection.

## 3. Geometry collection details

The geometry dataset was collected using Habitat-Sim/Habitat-Lab with:
- RGB and depth observations at 640 × 480.
- Depth stored as float32 in meters.
- Robot and camera pose information.
- Camera intrinsics.
- Navigation goals and collected expert navigation actions.

The collection validation reported:
- RGB/depth alignment.
- Expected array shapes and data types.
- Pose and intrinsics structure.
- Action alignment.
- Goal completion.
- Manifest consistency and scene-split consistency.

The three geometry split collection results were:
- Training: 475 episodes, 22,162 frames, 21,687 actions.
- Validation holdout: 25 episodes, 1,373 frames, 1,348 actions.
- Testing: 450 episodes, 21,101 frames, 20,651 actions.

## 4. PointNav generation details

Tested generation environment:
- Python 3.9.23.
- Habitat-Sim 0.3.3.
- Habitat-Lab 0.3.3.
- NumPy 1.26.4.

Generation parameters:
- Base seed: 42.
- Per-scene deterministic seed derived from the base seed and scene ID.
- Minimum geodesic distance: 1.0 m.
- Maximum geodesic distance: 30.0 m.
- Minimum geodesic/Euclidean ratio: 1.1.
- Retries per target: 50.
- Shortest-path trajectories: disabled.
- Output: one GZIP-compressed JSON dataset per scene, plus per-scene metadata.

Generation script:
`scripts/generate_hm3d_pointnav.py`

Example commands from the repository root:

```bash
conda activate habitat-nav-pointnav-stable

python scripts/generate_hm3d_pointnav.py --splits train
python scripts/generate_hm3d_pointnav.py --splits validation
python scripts/generate_hm3d_pointnav.py --splits test
```

The generator is resumable: valid existing scene files are verified and skipped. Avoid `--force` unless deliberately regenerating a scene.

## 5. Validation status

Reported final PointNav quality audit:
- Production scenes checked: 190.
- Episodes checked: 99,750.
- Errors: 0.
- Result: all dataset quality checks passed.

Reported scene-reference audit:
- Scene files checked: 190.
- Absolute scene references: 0.
- Mixed scene references: 0.

The PointNav generation summary reported all three splits complete:
- Training: 95/95 scenes and 95,000/95,000 episodes.
- Validation: 5/5 scenes and 250/250 episodes.
- Testing: 90/90 scenes and 4,500/4,500 episodes.

Geometry collection validations passed independently for each split. The audit summaries are included in the accompanying validation report.

## 6. Directory layout

```text
data/
├── raw/
│   ├── hm3d_train_geometry/episodes/
│   ├── hm3d_train_holdout/episodes/
│   └── hm3d_val_geometry/episodes/
├── generated/
│   └── pointnav/phase1a/
│       ├── train/
│       ├── validation/
│       ├── test/
│       └── manifests/
└── manifests/
    ├── hm3d_scene_splits.json
    ├── hm3d_train_geometry/manifest.json
    ├── hm3d_train_holdout/manifest.json
    └── hm3d_val_geometry/manifest.json
```

## 7. Access and usage

The shared Google Drive folder is the source for the large generated datasets. GitHub should contain source code, configuration, manifests that are appropriate for version control, and documentation—not the large raw geometry dataset.

When downloading the data, preserve the directory structure expected by the code. The scene paths in the PointNav records are project-relative, so the HM3D scene assets must be available under `data/scene_datasets/hm3d/` (or the configured equivalent) on each teammate's machine.

## 8. Known limitations and handoff notes

1. PointNav episode definitions do not include expert action trajectories because shortest-path trajectory generation was disabled.
2. The PointNav generation benchmark measured episode generation and serialization, not RGB-D replay or expert-action recording.
3. Geometry expert actions are in the geometry collection and should not be confused with PointNav `shortest_paths`.
4. The original small non-HM3D pilot is development data and is not part of the HM3D production split.
5. Some Habitat semantic-annotation warnings were observed during simulator work; RGB-D rendering and navmesh navigation were validated independently.
6. Test data must remain reserved for final evaluation.
7. Teammates should verify local HM3D asset paths and run a small dataset-loading smoke test after downloading.

## 9. Files included in the handoff

- `data/generated/pointnav/phase1a/README.md`
- `data/generated/pointnav/phase1a/manifests/dataset_summary.json`
- `data/generated/pointnav/phase1a/manifests/generation_manifest.json`
- `data/generated/pointnav/phase1a/manifests/validation_report.json`
- `PHASE1A_DATASET_HANDOFF.md`
- Geometry split manifests and master scene split manifest.
- Collection and generation source scripts/configurations in the Part A Git branch.
