
"""Validation utilities for the TinyStream-Nav processed dataset."""

from collections import Counter

import numpy as np
from PIL import Image

from preprocessing.dataset import TinyStreamDataset


def validate_processed_dataset(dataset_root="."):
    """
    Validate all processed RGB, depth, mask, and geometry observations.

    Returns:
        A dictionary containing validation statistics and errors.
    """

    report = {
        "valid": True,
        "total_observations": 0,
        "episodes": 0,
        "rgb_frames": 0,
        "depth_frames": 0,
        "mask_frames": 0,
        "geometry_frames": 0,
        "invalid_depth_pixels": 0,
        "valid_depth_pixels": 0,
        "errors": [],
    }

    try:
        dataset = TinyStreamDataset(dataset_root)
    except Exception as exc:
        report["valid"] = False
        report["errors"].append(str(exc))
        return report

    report["total_observations"] = len(dataset)
    report["episodes"] = len(
        set(sample["episode_id"] for sample in dataset.samples)
    )

    for index, sample_info in enumerate(dataset.samples):
        episode_id = sample_info["episode_id"]
        frame_id = sample_info["frame_id"]
        sample_name = f"{episode_id}/{frame_id}"

        try:
            # Validate RGB image.
            with Image.open(sample_info["rgb_path"]) as image:
                if image.mode != "RGB":
                    raise ValueError(
                        f"RGB image has incorrect mode: {image.mode}"
                    )

                if image.size != (448, 336):
                    raise ValueError(
                        f"RGB image has incorrect size: {image.size}"
                    )

                rgb = np.asarray(image)

            if rgb.dtype != np.uint8:
                raise ValueError("RGB image must use uint8.")

            report["rgb_frames"] += 1

            # Validate depth.
            depth = np.load(
                sample_info["depth_path"],
                allow_pickle=False,
            )

            if depth.shape != (336, 448):
                raise ValueError(
                    f"Incorrect depth shape: {depth.shape}"
                )

            if depth.dtype != np.float32:
                raise ValueError(
                    f"Incorrect depth dtype: {depth.dtype}"
                )

            if not np.all(np.isfinite(depth)):
                raise ValueError("Depth contains NaN or infinity.")

            if np.any(depth < 0):
                raise ValueError("Depth contains negative values.")

            valid_depth = depth > 0

            report["valid_depth_pixels"] += int(
                np.count_nonzero(valid_depth)
            )

            report["invalid_depth_pixels"] += int(
                np.count_nonzero(~valid_depth)
            )

            report["depth_frames"] += 1

            # Validate mask.
            mask = np.load(
                sample_info["mask_path"],
                allow_pickle=False,
            )

            if mask.shape != (336, 448):
                raise ValueError(
                    f"Incorrect mask shape: {mask.shape}"
                )

            if mask.dtype != np.uint8:
                raise ValueError(
                    f"Incorrect mask dtype: {mask.dtype}"
                )

            if not np.all(np.isin(mask, [0, 255])):
                raise ValueError(
                    "Mask contains values other than 0 and 255."
                )

            if not np.array_equal(mask == 255, valid_depth):
                raise ValueError(
                    "Mask does not match valid depth pixels."
                )

            report["mask_frames"] += 1

            # Validate geometry.
            geometry = np.load(
                sample_info["geometry_path"],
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

            report["geometry_frames"] += 1

        except Exception as exc:
            report["errors"].append(
                f"{sample_name}: {exc}"
            )

    report["valid"] = len(report["errors"]) == 0

    return report


def print_validation_report(report):
    """Print a readable processed dataset validation report."""

    print("\n========== PROCESSED DATASET VALIDATION ==========")

    print("Validation status:", "PASSED" if report["valid"] else "FAILED")
    print("Total observations:", report["total_observations"])
    print("Episodes:", report["episodes"])

    print("\nValidated frames:")
    print("RGB:", report["rgb_frames"])
    print("Depth:", report["depth_frames"])
    print("Masks:", report["mask_frames"])
    print("Geometry:", report["geometry_frames"])

    print("\nDepth pixel statistics:")
    print("Valid pixels:", report["valid_depth_pixels"])
    print("Invalid pixels:", report["invalid_depth_pixels"])

    if report["errors"]:
        print("\nErrors:")

        for error in report["errors"]:
            print("-", error)

    else:
        print("\nNo validation errors found.")

    print("==================================================\n")


if __name__ == "__main__":
    validation_report = validate_processed_dataset(".")
    print_validation_report(validation_report)
