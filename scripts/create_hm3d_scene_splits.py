
from pathlib import Path
import json
import random
import os

ROOT = Path.cwd()
HM3D = ROOT / "data/scene_datasets/hm3d"
OUTPUT = ROOT / "data/manifests/hm3d_scene_splits.json"
SEED = 42


def collect_scenes(split):
    files = sorted((HM3D / split).rglob("*.basis.glb"))
    return {
        p.parent.name: p.relative_to(ROOT).as_posix()
        for p in files
    }


train = collect_scenes("train")
val = collect_scenes("val")
minival = collect_scenes("minival")

assert len(train) == 800, f"Train: {len(train)}"
assert len(val) == 100, f"Val: {len(val)}"
assert len(minival) == 10, f"Minival: {len(minival)}"

assert not (set(train) & set(val))
assert set(minival).issubset(set(val))

rng = random.Random(SEED)
selected = rng.sample(sorted(train), 100)

geometry_train = sorted(selected[:95])
geometry_holdout = sorted(selected[95:])
geometry_test = sorted(set(val) - set(minival))
development_excluded = sorted(minival)


def records(ids, source):
    return [
        {
            "scene_id": sid,
            "scene_path": source[sid]
        }
        for sid in ids
    ]


groups = {
    "geometry_train": records(geometry_train, train),
    "geometry_validation_holdout": records(geometry_holdout, train),
    "geometry_test": records(geometry_test, val),
    "development_excluded": records(development_excluded, minival)
}

sets = {
    name: {item["scene_id"] for item in items}
    for name, items in groups.items()
}

names = list(sets)

for i, name in enumerate(names):
    for other in names[i + 1:]:
        assert not (sets[name] & sets[other]), (
            f"Scene leakage: {name} / {other}"
        )

assert len(geometry_train) == 95
assert len(geometry_holdout) == 5
assert len(geometry_test) == 90
assert len(development_excluded) == 10

manifest = {
    "schema_version": 1,
    "dataset": "HM3D",
    "dataset_version": "v0.2",
    "random_seed": SEED,
    "selection_policy": (
        "100 official train scenes selected: "
        "95 geometry training, 5 validation holdout. "
        "Official val scenes used for testing, "
        "excluding 10 minival development scenes."
    ),
    "source_scene_counts": {
        "train": len(train),
        "val": len(val),
        "minival": len(minival)
    },
    "assignments": groups,
    "assignment_counts": {
        name: len(items)
        for name, items in groups.items()
    }
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

if OUTPUT.exists():
    raise FileExistsError(
        f"Manifest already exists: {OUTPUT}"
    )

temporary = OUTPUT.with_suffix(".json.tmp")

with temporary.open("w") as f:
    json.dump(manifest, f, indent=2)
    f.write("\n")

os.replace(temporary, OUTPUT)

print("\n===== HM3D SCENE SPLIT CREATED =====")

for name, items in groups.items():
    print(f"{name}: {len(items)} scenes")

print("\nRandom seed:", SEED)
print("Manifest:", OUTPUT)
print("\nSCENE SPLIT VALIDATION: PASSED")
