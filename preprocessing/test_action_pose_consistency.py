
import json
import pytest
from pathlib import Path

import numpy as np


DATA_ROOT = Path("data/raw/episodes")

TRANSLATION_TOLERANCE = 1e-5
ROTATION_TOLERANCE = 1e-3

EXPECTED_ROTATION = {
    "turn_left": 10.0,
    "turn_right": -10.0,
    "move_forward": 0.0,
}


def signed_yaw_change(rotation1, rotation2):
    """Calculate signed yaw change between consecutive camera poses."""
    relative_rotation = rotation1.T @ rotation2

    return np.degrees(
        np.arctan2(
            relative_rotation[0, 2],
            relative_rotation[0, 0],
        )
    )


def test_action_pose_consistency():
    episodes = sorted(DATA_ROOT.glob("episode_*"))

    if not episodes:
        pytest.skip(
            "Raw episodes are unavailable. "
            "This dataset-dependent test requires data/raw/episodes."
        )

    checked_transitions = 0

    for episode in episodes:
        with open(episode / "actions.json") as f:
            actions = json.load(f)["actions"]

        pose_dir = episode / "poses"

        for action in actions:
            source = action["source_frame"]
            target = action["target_frame"]
            action_name = action["action"]

            assert target == source + 1, (
                f"{episode.name}: non-consecutive transition "
                f"{source} -> {target}"
            )

            source_path = pose_dir / f"{source:06d}.npz"
            target_path = pose_dir / f"{target:06d}.npz"

            assert source_path.exists(), f"Missing pose: {source_path}"
            assert target_path.exists(), f"Missing pose: {target_path}"

            with np.load(source_path) as p:
                pose1 = p["camera_pose"]

            with np.load(target_path) as p:
                pose2 = p["camera_pose"]

            assert pose1.shape == (4, 4)
            assert pose2.shape == (4, 4)
            assert np.isfinite(pose1).all()
            assert np.isfinite(pose2).all()

            # Check translation against recorded displacement.
            actual_displacement = np.linalg.norm(
                pose2[:3, 3] - pose1[:3, 3]
            )

            recorded_displacement = float(action["displacement_m"])

            assert abs(
                actual_displacement - recorded_displacement
            ) <= TRANSLATION_TOLERANCE, (
                f"{episode.name}: displacement mismatch "
                f"at {source}->{target}"
            )

            # Check signed camera rotation.
            rotation_change = signed_yaw_change(
                pose1[:3, :3],
                pose2[:3, :3],
            )

            assert action_name in EXPECTED_ROTATION, (
                f"Unexpected action type: {action_name}"
            )

            expected_rotation = EXPECTED_ROTATION[action_name]

            assert abs(
                rotation_change - expected_rotation
            ) <= ROTATION_TOLERANCE, (
                f"{episode.name}: rotation mismatch for "
                f"{action_name} at {source}->{target}. "
                f"Expected {expected_rotation}°, "
                f"got {rotation_change:.6f}°"
            )

            checked_transitions += 1

    print(
        f"\nValidated {len(episodes)} episodes "
        f"and {checked_transitions} action transitions."
    )
