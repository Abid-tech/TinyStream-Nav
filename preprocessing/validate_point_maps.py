
"""Validation utilities for TinyStream-Nav point maps."""

from pathlib import Path

import numpy as np


def validate_point_maps(dataset_root="."):
    """Validate point maps against their depth and validity masks."""

    dataset_root = Path(dataset_root)
    processed_root = dataset_root / "data" / "processed"

    geometry_root = processed_root / "geometry"
    depth_root = processed_root / "depth"
    mask_root = processed_root / "masks"

    report = {
        "valid": True,
        "total_maps": 0,
        "valid_maps": 0,
        "episodes": 0,
        "errors": [],
    }

    if not geometry_root.is_dir():
        report["valid"] = False
        report["errors"].append(
            f"Point map directory not found: {geometry_root}"
        )
        return report

    episode_dirs = sorted(
        path for path in geometry_root.iterdir()
        if path.is_dir()
    )

    report["episodes"] = len(episode_dirs)

    for episode_dir in episode_dirs:
        episode_id = episode_dir.name

        for point_path in sorted(episode_dir.glob("*.npy")):
            report["total_maps"] += 1

            frame_id = point_path.stem

            depth_path = (
                depth_root / episode_id / f"{frame_id}.npy"
            )

            mask_path = (
                mask_root / episode_id
                / f"{frame_id}_mask.npy"
            )

            try:
                if not depth_path.is_file():
                    raise FileNotFoundError(
                        f"Missing depth file: {depth_path}"
                    )

                if not mask_path.is_file():
                    raise FileNotFoundError(
                        f"Missing mask file: {mask_path}"
                    )

                points = np.load(
                    point_path,
                    allow_pickle=False,
                )

                depth = np.load(
                    depth_path,
                    allow_pickle=False,
                )

                mask = np.load(
                    mask_path,
                    allow_pickle=False,
                )

                if points.shape != (336, 448, 3):
                    raise ValueError(
                        f"Incorrect point map shape: {points.shape}"
                    )

                if points.dtype != np.float32:
                    raise ValueError(
                        f"Incorrect point map dtype: {points.dtype}"
                    )

                if not np.all(np.isfinite(points)):
                    raise ValueError(
                        "Point map contains NaN or infinity."
                    )

                if not np.array_equal(
                    points[..., 2][mask == 255],
                    depth[mask == 255],
                ):
                    raise ValueError(
                        "Point map Z values do not match depth."
                    )

                if np.any(points[mask == 0] != 0):
                    raise ValueError(
                        "Invalid pixels are not zero."
                    )

                report["valid_maps"] += 1

            except Exception as exc:
                report["errors"].append(
                    f"{episode_id}/{frame_id}: {exc}"
                )

    report["valid"] = len(report["errors"]) == 0

    return report


def print_point_map_report(report):
    """Print point map validation results."""

    print("\n========== POINT MAP VALIDATION ==========")

    print(
        "Validation status:",
        "PASSED" if report["valid"] else "FAILED",
    )

    print("Episodes:", report["episodes"])
    print("Total maps:", report["total_maps"])
    print("Valid maps:", report["valid_maps"])

    if report["errors"]:
        print("\nErrors:")
        for error in report["errors"]:
            print("-", error)
    else:
        print("\nNo point map validation errors found.")

    print("==========================================\n")


if __name__ == "__main__":
    report = validate_point_maps(".")
    print_point_map_report(report)
