
"""Depth preprocessing for TinyStream-Nav."""

from pathlib import Path

import numpy as np
from PIL import Image


TARGET_WIDTH = 448
TARGET_HEIGHT = 336

EXPECTED_RAW_WIDTH = 640
EXPECTED_RAW_HEIGHT = 480


def resize_depth(depth, target_size=(TARGET_WIDTH, TARGET_HEIGHT)):
    """
    Resize a depth map using validity-weighted bilinear interpolation.

    Invalid depth values (zero, negative, NaN, or infinity)
    are excluded from interpolation.

    Args:
        depth: 2D depth array in meters.
        target_size: (width, height) of the output.

    Returns:
        resized_depth: float32 depth map in meters.
        valid_mask: uint8 mask (255 = valid, 0 = invalid).
    """

    depth = np.asarray(depth, dtype=np.float32)

    if depth.ndim != 2:
        raise ValueError("Depth input must be a 2D array.")

    if depth.size == 0:
        raise ValueError("Depth input is empty.")

    if not isinstance(target_size, (tuple, list)) or len(target_size) != 2:
        raise ValueError("target_size must be a (width, height) pair.")

    width, height = target_size

    if (
        not isinstance(width, (int, np.integer))
        or not isinstance(height, (int, np.integer))
        or isinstance(width, (bool, np.bool_))
        or isinstance(height, (bool, np.bool_))
    ):
        raise TypeError("Target dimensions must be integers.")

    if width <= 0 or height <= 0:
        raise ValueError("Target dimensions must be positive.")

    # Valid depth must be finite and strictly positive.
    valid = np.isfinite(depth) & (depth > 0)

    # Replace invalid values with zero before interpolation.
    valid_depth = np.where(valid, depth, 0.0).astype(np.float32)

    # Interpolate depth values and validity weights separately.
    depth_image = Image.fromarray(valid_depth)
    validity_image = Image.fromarray(valid.astype(np.float32))

    resized_weighted_depth = np.asarray(
        depth_image.resize(
            (width, height),
            resample=Image.Resampling.BILINEAR,
        ),
        dtype=np.float32,
    )

    resized_weights = np.asarray(
        validity_image.resize(
            (width, height),
            resample=Image.Resampling.BILINEAR,
        ),
        dtype=np.float32,
    )

    resized_depth = np.zeros((height, width), dtype=np.float32)

    output_valid = resized_weights > 1e-6

    # Normalize interpolated depth by the interpolated validity weights.
    resized_depth[output_valid] = (
        resized_weighted_depth[output_valid]
        / resized_weights[output_valid]
    )

    # Invalid output pixels remain zero.
    valid_mask = np.zeros((height, width), dtype=np.uint8)
    valid_mask[output_valid] = 255

    return resized_depth, valid_mask


def process_depth_file(input_path, output_depth_path, output_mask_path):
    """Load, resize, and save one depth map and its validity mask."""

    input_path = Path(input_path)
    output_depth_path = Path(output_depth_path)
    output_mask_path = Path(output_mask_path)

    if not input_path.is_file():
        raise FileNotFoundError(f"Depth file not found: {input_path}")

    try:
        depth = np.load(input_path, allow_pickle=False)
    except (OSError, ValueError, EOFError) as exc:
        raise ValueError(
            f"Could not read depth file: {input_path}"
        ) from exc

    resized_depth, valid_mask = resize_depth(depth)

    output_depth_path.parent.mkdir(parents=True, exist_ok=True)
    output_mask_path.parent.mkdir(parents=True, exist_ok=True)

    np.save(output_depth_path, resized_depth)
    np.save(output_mask_path, valid_mask)

    return resized_depth, valid_mask


def process_episode(
    episode_id,
    dataset_root,
    output_root=None,
):
    """Process every depth frame in one episode."""

    dataset_root = Path(dataset_root)

    if output_root is None:
        output_root = dataset_root / "data" / "processed"

    output_root = Path(output_root)

    input_dir = (
        dataset_root
        / "data"
        / "raw"
        / "episodes"
        / episode_id
        / "depth"
    )

    depth_output_dir = output_root / "depth" / episode_id
    mask_output_dir = output_root / "masks" / episode_id

    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"Depth input directory not found: {input_dir}"
        )

    depth_files = sorted(input_dir.glob("*.npy"))

    if not depth_files:
        raise FileNotFoundError(
            f"No depth files found in: {input_dir}"
        )

    processed_count = 0

    for depth_path in depth_files:
        frame_name = depth_path.name

        # Validate the raw sensor resolution.
        try:
            depth = np.load(depth_path, allow_pickle=False)
        except (OSError, ValueError, EOFError) as exc:
            raise ValueError(
                f"Could not read depth file: {depth_path}"
            ) from exc

        expected_shape = (
            EXPECTED_RAW_HEIGHT,
            EXPECTED_RAW_WIDTH,
        )

        if depth.shape != expected_shape:
            raise ValueError(
                f"Unexpected depth shape in {depth_path}: "
                f"got {depth.shape}, expected {expected_shape}"
            )

        output_depth_path = depth_output_dir / frame_name

        output_mask_path = (
            mask_output_dir / f"{depth_path.stem}_mask.npy"
        )

        resized_depth, valid_mask = resize_depth(depth)

        output_depth_path.parent.mkdir(
            parents=True, exist_ok=True
        )
        output_mask_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        np.save(output_depth_path, resized_depth)
        np.save(output_mask_path, valid_mask)

        processed_count += 1

    print(f"Processed {processed_count} depth frames.")
    return processed_count
