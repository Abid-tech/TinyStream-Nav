
"""Generate 3D point maps for TinyStream-Nav."""

import argparse
from pathlib import Path

from preprocessing.geometry_processor import process_episode


def generate_point_maps(
    dataset_root,
    fx,
    fy,
    cx,
    cy,
    output_root=None,
):
    """Generate point maps for every processed episode."""

    dataset_root = Path(dataset_root)

    depth_root = (
        dataset_root / "data" / "processed" / "depth"
    )

    if not depth_root.is_dir():
        raise FileNotFoundError(
            f"Depth directory not found: {depth_root}"
        )

    episode_dirs = sorted(
        path for path in depth_root.iterdir()
        if path.is_dir()
    )

    if not episode_dirs:
        raise RuntimeError("No depth episodes found.")

    total_frames = 0

    for episode_dir in episode_dirs:
        episode_id = episode_dir.name

        print(f"\nProcessing {episode_id}...")

        count = process_episode(
            episode_id=episode_id,
            dataset_root=dataset_root,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            output_root=output_root,
        )

        total_frames += count

    print("\n========== POINT MAP GENERATION ==========")
    print("Episodes processed:", len(episode_dirs))
    print("Point maps generated:", total_frames)
    print("===========================================\n")

    return total_frames


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate TinyStream-Nav point maps."
    )

    parser.add_argument("--dataset-root", default=".")
    parser.add_argument("--fx", type=float, required=True)
    parser.add_argument("--fy", type=float, required=True)
    parser.add_argument("--cx", type=float, required=True)
    parser.add_argument("--cy", type=float, required=True)
    parser.add_argument("--output-root", default=None)

    args = parser.parse_args()

    generate_point_maps(
        dataset_root=args.dataset_root,
        fx=args.fx,
        fy=args.fy,
        cx=args.cx,
        cy=args.cy,
        output_root=args.output_root,
    )
