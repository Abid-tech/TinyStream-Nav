"""Validate the Part B VGGT cache against the Part A episode manifest."""
import argparse
import json
from pathlib import Path

from preprocessing.teacher_cache import VGGTTeacherCache


def validate_teacher_cache(dataset_root, cache_root):
    dataset_root = Path(dataset_root)
    manifest_path = dataset_root / "data/manifests/sample_manifest.json"
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    cache = VGGTTeacherCache(cache_root)
    errors, summaries = [], []
    for record in manifest.get("episodes", []):
        episode_id = record["episode_id"]
        expected_frames = int(record["frame_count"])
        try:
            data = cache._load_episode(episode_id)
            actual_frames = len(data["frame_indices"])
            if actual_frames != expected_frames:
                errors.append(
                    f"{episode_id}: cache has {actual_frames} frames; "
                    f"manifest expects {expected_frames}"
                )
            if bool(data["pair_valid"][0]):
                errors.append(f"{episode_id}: first frame must not have a previous-pair label")
            summaries.append((episode_id, actual_frames))
        except Exception as exc:
            errors.append(f"{episode_id}: {exc}")

    report = {
        "valid": not errors,
        "episodes_checked": len(summaries),
        "frames_checked": sum(n for _, n in summaries),
        "coordinate_calibration": "NOT_APPROVED",
        "pose_supervision_enabled_by_default": False,
        "errors": errors,
    }
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default=".")
    parser.add_argument("--cache-root", default="data/teacher/vggt1b_w8")
    args = parser.parse_args()
    result = validate_teacher_cache(args.dataset_root, args.cache_root)
    raise SystemExit(0 if result["valid"] else 1)
