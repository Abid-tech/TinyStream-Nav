# HM3D PointNav Dataset — Phase 1A

## Overview

This directory contains generated HM3D v0.2 PointNav episode definitions for TinyStream-Nav.

The dataset is generated per scene from the scene assignments in:

`data/manifests/hm3d_scene_splits.json`

Each scene has an individual compressed Habitat-Lab PointNav dataset file (`.json.gz`) and a matching metadata file (`.meta.json`).

**Important:** These files contain PointNav episode definitions (start position, start rotation, goal, and episode information). Shortest-path trajectory generation was disabled. They do **not** contain expert action sequences or replayed RGB-D observations.

## Dataset splits

| Split | Scene assignment | Scenes | Episodes per scene | Total episodes |
|---|---|---:|---:|---:|
| Training | `geometry_train` | 95 | 1,000 | 95,000 |
| Validation | `geometry_validation_holdout` | 5 | 50 | 250 |
| Testing | `geometry_test` | 90 | 50 | 4,500 |
| Development excluded | `development_excluded` | 10 | 0 | 0 |
| **Total assigned scenes / generated episodes** | | **200** | | **99,750** |

The 10 development-excluded scenes are not included in production PointNav generation. The test split is reserved for final evaluation and should not be used for training, tuning, or model selection.

## Directory layout

```text
data/generated/pointnav/phase1a/
├── train/
│   ├── <scene-id>.json.gz
│   └── <scene-id>.meta.json
├── validation/
│   ├── <scene-id>.json.gz
│   └── <scene-id>.meta.json
├── test/
│   ├── <scene-id>.json.gz
│   └── <scene-id>.meta.json
└── manifests/
    ├── generation_manifest.json
    └── dataset_summary.json
```

There is one compressed dataset and one metadata file per generated scene:
- Training: 95 scene files.
- Validation: 5 scene files.
- Testing: 90 scene files.
- Total: 190 scene files and 190 matching metadata files.

## Generation environment

| Component | Version / setting |
|---|---|
| Python | 3.9.23 |
| Habitat-Sim | 0.3.3 |
| Habitat-Lab | 0.3.3 |
| NumPy | 1.26.4 |
| Base random seed | 42 |
| Per-scene seed | Deterministically derived from base seed and scene ID |
| Minimum geodesic distance | 1.0 m |
| Maximum geodesic distance | 30.0 m |
| Minimum geodesic / Euclidean ratio | 1.1 |
| Retries per target | 50 |
| Shortest-path trajectories | Disabled |
| Output format | GZIP-compressed Habitat-Lab PointNav JSON |

## Reproduce or resume generation

From the repository root, activate the tested environment:

```bash
conda activate habitat-nav-pointnav-stable
```

Generate or resume all splits:

```bash
python scripts/generate_hm3d_pointnav.py
```

Generate a single split:

```bash
python scripts/generate_hm3d_pointnav.py --splits train
python scripts/generate_hm3d_pointnav.py --splits validation
python scripts/generate_hm3d_pointnav.py --splits test
```

The generator verifies completed scene outputs and skips valid existing files. Do not use `--force` for routine resume; it regenerates existing scene datasets.

## Loading an individual scene dataset

From the repository root:

```python
import gzip
from pathlib import Path
from habitat.datasets.pointnav.pointnav_dataset import PointNavDatasetV1

dataset_path = Path(
    "data/generated/pointnav/phase1a/train/<scene-id>.json.gz"
)

with gzip.open(dataset_path, "rt", encoding="utf-8") as f:
    dataset_json = f.read()

dataset = PointNavDatasetV1()
dataset.from_json(dataset_json)

print("Episodes:", len(dataset.episodes))
print("First episode:", dataset.episodes[0])
```

Replace `<scene-id>` with the desired scene ID and change `train` to `validation` or `test` as needed.

Scene references in the generated episode files use project-relative paths such as:

`data/scene_datasets/hm3d/train/<scene-folder>/<scene>.basis.glb`

The corresponding HM3D scene assets and scene dataset configuration must be available at the expected project-relative paths for simulation.

## Manifests and integrity information

- `manifests/generation_manifest.json`: per-scene generation records and metadata.
- `manifests/dataset_summary.json`: aggregate split completion summary.
- Each `<scene-id>.meta.json`: scene ID, split, episode count, seed, generation parameters, timing, distance statistics, compressed size, and SHA-256 checksum.

The recorded production generation summary reports:
- Training: 95/95 scenes, 95,000/95,000 episodes.
- Validation: 5/5 scenes, 250/250 episodes.
- Testing: 90/90 scenes, 4,500/4,500 episodes.
- Total: 99,750 episodes.

A separate final quality audit reported 190 scenes checked, 99,750 episodes checked, and zero errors. A separate scene-reference audit reported 190 scene files checked, zero absolute scene references, and zero mixed scene references. See the delivered `validation_report.json` for the audit summary.

## Scope and limitations

1. This is an episode-definition dataset, not a trajectory dataset.
2. `is_gen_shortest_path` was set to `False`; shortest-path trajectories were not generated or stored.
3. Expert actions and RGB-D observations are part of the separate geometry collection, not these PointNav JSON files.
4. Successful episode generation and structural validation do not, by themselves, establish expert replay success or policy performance.
5. Keep the test split reserved for final evaluation.
