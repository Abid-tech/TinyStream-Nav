
"""Validation utilities for TinyStream-Nav temporal datasets."""

from preprocessing.temporal_dataset import TinyStreamTemporalDataset


def validate_temporal_dataset(
    dataset_root=".",
    sequence_length=3,
    stride=1,
):
    """Validate temporal windows, frame ordering, and tensor shapes."""

    report = {
        "valid": True,
        "total_windows": 0,
        "episodes": set(),
        "errors": [],
    }

    try:
        dataset = TinyStreamTemporalDataset(
            dataset_root,
            sequence_length=sequence_length,
            stride=stride,
        )

        report["total_windows"] = len(dataset)

        if not dataset.windows:
            report["errors"].append(
                "No temporal windows were generated."
            )

        # Track window positions independently for each episode.
        previous_starts = {}

        expected_shapes = {
            "rgb_sequence": (
                sequence_length, 3, 336, 448
            ),
            "depth_sequence": (
                sequence_length, 1, 336, 448
            ),
            "mask_sequence": (
                sequence_length, 1, 336, 448
            ),
            "geometry_sequence": (
                sequence_length, 3, 336, 448
            ),
            "target_rgb": (3, 336, 448),
            "target_depth": (1, 336, 448),
            "target_mask": (1, 336, 448),
            "target_geometry": (3, 336, 448),
        }

        for index, window in enumerate(dataset.windows):
            episode_id = window["episode_id"]
            report["episodes"].add(episode_id)

            indices = (
                window["input_indices"]
                + [window["target_index"]]
            )

            samples = [
                dataset.dataset.dataset.samples[i]
                for i in indices
            ]

            # Check episode isolation.
            if any(
                sample["episode_id"] != episode_id
                for sample in samples
            ):
                report["errors"].append(
                    f"Window {index} crosses episode boundaries."
                )
                continue

            # Check consecutive frame ordering.
            frame_numbers = [
                int(sample["frame_id"])
                for sample in samples
            ]

            expected_frames = list(
                range(
                    frame_numbers[0],
                    frame_numbers[0] + sequence_length + 1,
                )
            )

            if frame_numbers != expected_frames:
                report["errors"].append(
                    f"Window {index} has non-consecutive frames: "
                    f"{frame_numbers}"
                )

            # Check the temporal dataset's recorded frame IDs.
            expected_input_ids = [
                f"{number:06d}"
                for number in frame_numbers[:-1]
            ]

            expected_target_id = f"{frame_numbers[-1]:06d}"

            if window.get("frame_ids") != expected_input_ids:
                report["errors"].append(
                    f"Window {index} has incorrect input frame IDs."
                )

            if window.get("target_frame_id") != expected_target_id:
                report["errors"].append(
                    f"Window {index} has incorrect target frame ID."
                )

            # Check stride between windows in the same episode.
            start_frame = frame_numbers[0]

            if episode_id in previous_starts:
                expected_start = (
                    previous_starts[episode_id] + stride
                )

                if start_frame != expected_start:
                    report["errors"].append(
                        f"Incorrect stride in {episode_id}: "
                        f"expected frame {expected_start}, "
                        f"got {start_frame}."
                    )

            previous_starts[episode_id] = start_frame

            # Validate tensor dimensions for every window.
            try:
                item = dataset[index]

                for key, expected_shape in expected_shapes.items():
                    actual_shape = tuple(item[key].shape)

                    if actual_shape != expected_shape:
                        report["errors"].append(
                            f"Window {index}: {key} has shape "
                            f"{actual_shape}; expected {expected_shape}."
                        )

                # Check that the returned episode matches the window.
                if item["episode_id"] != episode_id:
                    report["errors"].append(
                        f"Window {index} has an incorrect episode ID."
                    )

                if item["frame_ids"] != expected_input_ids:
                    report["errors"].append(
                        f"Window {index} returned incorrect input frame IDs."
                    )

                if item["target_frame_id"] != expected_target_id:
                    report["errors"].append(
                        f"Window {index} returned an incorrect target frame ID."
                    )

            except Exception as exc:
                report["errors"].append(
                    f"Could not load window {index}: {exc}"
                )

    except Exception as exc:
        report["errors"].append(str(exc))

    report["episodes"] = len(report["episodes"])
    report["valid"] = len(report["errors"]) == 0

    return report


def print_temporal_validation_report(report):
    """Print a readable temporal validation report."""

    print("\n========== TEMPORAL DATASET VALIDATION ==========")

    print(
        "Validation status:",
        "PASSED" if report["valid"] else "FAILED",
    )

    print("Total windows:", report["total_windows"])
    print("Episodes:", report["episodes"])

    if report["errors"]:
        print("\nErrors:")

        for error in report["errors"]:
            print("-", error)

    else:
        print("\nNo temporal validation errors found.")

    print("=================================================\n")


if __name__ == "__main__":
    report = validate_temporal_dataset()
    print_temporal_validation_report(report)
