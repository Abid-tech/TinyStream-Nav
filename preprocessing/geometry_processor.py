
"""3D geometry processing for TinyStream-Nav."""

from pathlib import Path

import numpy as np


def depth_to_point_map(
    depth,
    fx,
    fy,
    cx,
    cy,
    valid_mask=None,
):
    """
    Convert a depth map into a 3D camera-coordinate point map.

    Coordinate convention:
        X: right
        Y: down
        Z: forward

    Args:
        depth: 2D depth map in meters.
        fx, fy: Camera focal lengths in pixels.
        cx, cy: Principal point coordinates in pixels.
        valid_mask: Optional validity mask (255 = valid, 0 = invalid).

    Returns:
        Float32 point map with shape (H, W, 3).
        Invalid pixels are represented by zero vectors.
    """

    depth = np.asarray(depth, dtype=np.float32)

    if depth.ndim != 2:
        raise ValueError("Depth input must be a 2D array.")

    if not np.all(np.isfinite(depth)):
        raise ValueError("Depth contains NaN or infinity.")

    if fx <= 0 or fy <= 0:
        raise ValueError("Focal lengths must be positive.")

    height, width = depth.shape

    u, v = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )

    valid = depth > 0

    if valid_mask is not None:
        valid_mask = np.asarray(valid_mask)

        if valid_mask.shape != depth.shape:
            raise ValueError("Validity mask shape must match depth.")

        valid &= valid_mask == 255

    z = depth
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy

    point_map = np.stack([x, y, z], axis=-1).astype(np.float32)

    # Set invalid points to zero.
    point_map[~valid] = 0.0

    return point_map


def process_depth_file(
    depth_path,
    output_path,
    fx,
    fy,
    cx,
    cy,
    mask_path=None,
):
    """Generate and save a point map from one depth file."""

    depth_path = Path(depth_path)
    output_path = Path(output_path)

    if not depth_path.is_file():
        raise FileNotFoundError(
            f"Depth file not found: {depth_path}"
        )

    depth = np.load(depth_path, allow_pickle=False)

    valid_mask = None

    if mask_path is not None:
        mask_path = Path(mask_path)

        if not mask_path.is_file():
            raise FileNotFoundError(
                f"Mask file not found: {mask_path}"
            )

        valid_mask = np.load(mask_path, allow_pickle=False)

    point_map = depth_to_point_map(
        depth,
        fx,
        fy,
        cx,
        cy,
        valid_mask,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.save(output_path, point_map)

    return point_map


def process_episode(
    episode_id,
    dataset_root,
    fx,
    fy,
    cx,
    cy,
    output_root=None,
):
    """Generate point maps for all depth frames in an episode."""

    dataset_root = Path(dataset_root)

    if output_root is None:
        output_root = dataset_root / "data" / "processed"

    output_root = Path(output_root)

    depth_dir = output_root / "depth" / episode_id
    mask_dir = output_root / "masks" / episode_id
    geometry_dir = output_root / "geometry" / episode_id

    if not depth_dir.is_dir():
        raise FileNotFoundError(
            f"Depth directory not found: {depth_dir}"
        )

    depth_files = sorted(depth_dir.glob("*.npy"))

    if not depth_files:
        raise FileNotFoundError(
            f"No depth files found in: {depth_dir}"
        )

    processed_count = 0

    for depth_path in depth_files:
        frame_id = depth_path.stem
        mask_path = mask_dir / f"{frame_id}_mask.npy"
        output_path = geometry_dir / f"{frame_id}.npy"

        process_depth_file(
            depth_path,
            output_path,
            fx,
            fy,
            cx,
            cy,
            mask_path,
        )

        processed_count += 1

    print(f"Generated {processed_count} point maps.")
    return processed_count
