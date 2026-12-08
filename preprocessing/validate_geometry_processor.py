
"""Validation utilities for TinyStream-Nav geometry maps."""

from pathlib import Path

import numpy as np


def validate_geometry_processor(dataset_root="."):
    """Validate all processed geometry maps."""

    dataset_root = Path(dataset_root)
    geometry_root = dataset_root / "data" / "processed" / "geometry"
    depth_root = dataset_root / "data" / "processed" / "depth"
    mask_root = dataset_root / "data" / "processed" / "masks"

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
            f"Geometry directory not found: {geometry_root}"
        )
        return report

    episode_dirs = sorted(
        path for path in geometry_root.iterdir()
        if path.is_dir()
    )

    report["episodes"] = len(episode_dirs)

    for episode_dir in episode_dirs:
        episode_id = episode_dir.name

        depth_dir = depth_root / episode_id
        mask_dir = mask_root / episode_id

        for geometry_path in sorted(episode_dir.glob("*.npy")):
            report["total_maps"] += 1

            frame_id = geometry_path.stem

            depth_path = depth_dir / f"{frame_id}.npy"
            mask_path = mask_dir / f"{frame_id}_mask.npy"

            try:
                if not depth_path.is_file():
                    raise FileNotFoundError(
                        f"Missing depth file: {depth_path}"
                    )

                if not mask_path.is_file():
                    raise FileNotFoundError(
                        f"Missing mask file: {mask_path}"
                    )

                geometry = np.load(
                    geometry_path,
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

                if geometry.shape != (336, 448, 3):
                    raise ValueError(
                        f"Incorrect geometry shape: {geometry.shape}"
                    )

                if geometry.dtype != np.float32:
                    raise ValueError(
                        f"Incorrect geometry dtype: {geometry.dtype}"
                    )

                if not np.all(np.isfinite(geometry)):
                    raise ValueError(
                        "Geometry contains NaN or infinity."
                    )

                if depth.shape != (336, 448):
                    raise ValueError(
                        f"Incorrect depth shape: {depth.shape}"
                    )

                if mask.shape != (336, 448):
                    raise ValueError(
                        f"Incorrect mask shape: {mask.shape}"
                    )

                if not np.array_equal(
                    geometry[..., 2][mask == 255],
                    depth[mask == 255],
                ):
                    raise ValueError(
                        "Geometry Z values do not match valid depth."
                    )

                if np.any(geometry[mask == 0] != 0):
                    raise ValueError(
                        "Invalid geometry pixels are not zero."
                    )

                report["valid_maps"] += 1

            except Exception as exc:
                report["errors"].append(
                    f"{episode_id}/{frame_id}: {exc}"
                )

    report["valid"] = len(report["errors"]) == 0

    return report


def print_geometry_validation_report(report):
    """Print geometry validation results."""

    print("\n========== GEOMETRY VALIDATION ==========")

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
        print("\nNo geometry validation errors found.")

    print("=========================================\n")


if __name__ == "__main__":
    report = validate_geometry_processor(".")
    print_geometry_validation_report(report)
