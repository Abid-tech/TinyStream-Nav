
from pathlib import Path

import numpy as np
from PIL import Image


# Existing processed depth dimensions
TARGET_WIDTH = 448
TARGET_HEIGHT = 336

# New depth dimensions for model supervision
DEPTH_64_WIDTH = 64
DEPTH_64_HEIGHT = 64

# Raw Habitat depth dimensions
EXPECTED_RAW_WIDTH = 640
EXPECTED_RAW_HEIGHT = 480


def _validate_depth_input(depth):
    """Validate and convert a depth map to float32."""

    depth = np.asarray(depth, dtype=np.float32)

    if depth.ndim != 2:
        raise ValueError("Depth input must be a 2D array.")

    if depth.size == 0:
        raise ValueError("Depth input is empty.")

    return depth


def _validate_target_size(target_size):
    """Validate a (width, height) target size."""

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

    return int(width), int(height)


def resize_depth(depth, target_size=(TARGET_WIDTH, TARGET_HEIGHT)):
    """
    Resize depth using validity-weighted bilinear interpolation.

    Invalid depth values (zero, negative, NaN, infinity)
    are excluded from interpolation.

    Returns:
        resized_depth: float32 depth map in meters.
        valid_mask: uint8 mask (255 = valid, 0 = invalid).
    """

    depth = _validate_depth_input(depth)
    width, height = _validate_target_size(target_size)

    valid = np.isfinite(depth) & (depth > 0)

    valid_depth = np.where(valid, depth, 0.0).astype(np.float32)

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

    resized_depth[output_valid] = (
        resized_weighted_depth[output_valid]
        / resized_weights[output_valid]
    )

    valid_mask = np.zeros((height, width), dtype=np.uint8)
    valid_mask[output_valid] = 255

    return resized_depth, valid_mask


def resize_depth_64(depth, target_size=(DEPTH_64_WIDTH, DEPTH_64_HEIGHT)):
    """
    Downsample depth to 64x64 using validity-aware area averaging.

    Invalid pixels (zero, negative, NaN, infinity) are excluded.

    The depth and validity maps are downsampled separately.
    Their ratio gives the average of valid depth contributions.

    Returns:
        resized_depth: float32 array (64, 64), in meters.
        depth_mask: uint8 array (64, 64), 255 = valid, 0 = invalid.
    """

    depth = _validate_depth_input(depth)
    width, height = _validate_target_size(target_size)

    if (width, height) != (DEPTH_64_WIDTH, DEPTH_64_HEIGHT):
        raise ValueError("resize_depth_64 requires target_size=(64, 64).")

    valid = np.isfinite(depth) & (depth > 0)

    weighted_depth = np.where(
        valid,
        depth,
        0.0,
    ).astype(np.float32)

    validity = valid.astype(np.float32)

    depth_image = Image.fromarray(weighted_depth, mode="F")
    validity_image = Image.fromarray(validity, mode="F")

    numerator = np.asarray(
        depth_image.resize(
            (width, height),
            resample=Image.Resampling.BOX,
        ),
        dtype=np.float32,
    )

    denominator = np.asarray(
        validity_image.resize(
            (width, height),
            resample=Image.Resampling.BOX,
        ),
        dtype=np.float32,
    )

    resized_depth = np.zeros((height, width), dtype=np.float32)

    output_valid = denominator > 1e-8

    resized_depth[output_valid] = (
        numerator[output_valid] / denominator[output_valid]
    )

    depth_mask = np.zeros((height, width), dtype=np.uint8)
    depth_mask[output_valid] = 255

    return resized_depth, depth_mask


def process_depth_file(input_path, output_depth_path, output_mask_path):
    """Load, resize to 448x336, and save one depth map and mask."""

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


def process_depth_64_file(input_path, output_depth_path, output_mask_path):
    """Load, resize to 64x64, and save depth and validity mask."""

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

    resized_depth, depth_mask = resize_depth_64(depth)

    output_depth_path.parent.mkdir(parents=True, exist_ok=True)
    output_mask_path.parent.mkdir(parents=True, exist_ok=True)

    np.save(output_depth_path, resized_depth)
    np.save(output_mask_path, depth_mask)

    return resized_depth, depth_mask


def process_episode(episode_id, dataset_root, output_root=None):
    """
    Process every raw depth frame in one episode to 448x336.

    Existing behavior and output directory are preserved.
    """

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

        resized_depth, valid_mask = resize_depth(depth)

        output_depth_path = depth_output_dir / depth_path.name
        output_mask_path = (
            mask_output_dir / f"{depth_path.stem}_mask.npy"
        )

        output_depth_path.parent.mkdir(parents=True, exist_ok=True)
        output_mask_path.parent.mkdir(parents=True, exist_ok=True)

        np.save(output_depth_path, resized_depth)
        np.save(output_mask_path, valid_mask)

        processed_count += 1

    print(f"Processed {processed_count} depth frames at 448x336.")
    return processed_count


def process_episode_64(episode_id, dataset_root, output_root=None):
    """
    Process every raw depth frame in one episode to 64x64.

    Outputs:
        data/processed/depth_64/<episode_id>/
        data/processed/depth_masks_64/<episode_id>/
    """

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

    depth_output_dir = output_root / "depth_64" / episode_id
    mask_output_dir = output_root / "depth_masks_64" / episode_id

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

        resized_depth, depth_mask = resize_depth_64(depth)

        output_depth_path = depth_output_dir / depth_path.name
        output_mask_path = (
            mask_output_dir / f"{depth_path.stem}_mask.npy"
        )

        output_depth_path.parent.mkdir(parents=True, exist_ok=True)
        output_mask_path.parent.mkdir(parents=True, exist_ok=True)

        np.save(output_depth_path, resized_depth)
        np.save(output_mask_path, depth_mask)

        processed_count += 1

    print(f"Processed {processed_count} depth frames at 64x64.")
    return processed_count
