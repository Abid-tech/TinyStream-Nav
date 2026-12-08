
"""RGB image preprocessing for TinyStream-Nav."""

from pathlib import Path

from PIL import Image


TARGET_WIDTH = 448
TARGET_HEIGHT = 336


def resize_rgb(image, target_size=(TARGET_WIDTH, TARGET_HEIGHT)):
    """
    Convert an image to RGB and resize it using bicubic interpolation.

    Args:
        image: PIL Image object.
        target_size: (width, height).

    Returns:
        Resized RGB PIL Image.
    """

    if not isinstance(image, Image.Image):
        raise TypeError("Input must be a PIL Image.")

    width, height = target_size

    if width <= 0 or height <= 0:
        raise ValueError("Target dimensions must be positive.")

    image = image.convert("RGB")

    return image.resize(
        (width, height),
        resample=Image.Resampling.BICUBIC,
    )


def process_rgb_file(input_path, output_path):
    """Load, resize, and save one RGB image."""

    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.is_file():
        raise FileNotFoundError(f"RGB image not found: {input_path}")

    with Image.open(input_path) as image:
        processed_image = resize_rgb(image)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    processed_image.save(output_path, format="PNG")

    return processed_image.size


def process_episode(episode_id, dataset_root, output_root=None):
    """Process every RGB frame in one episode."""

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
        / "rgb"
    )

    output_dir = output_root / "rgb" / episode_id

    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"RGB input directory not found: {input_dir}"
        )

    image_files = sorted(
        path for path in input_dir.iterdir()
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )

    if not image_files:
        raise FileNotFoundError(
            f"No RGB images found in: {input_dir}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    processed_count = 0

    for image_path in image_files:
        output_path = output_dir / f"{image_path.stem}.png"

        process_rgb_file(image_path, output_path)
        processed_count += 1

    print(f"Processed {processed_count} RGB frames.")
    return processed_count
