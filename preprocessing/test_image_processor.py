
"""Tests for shared RGB preprocessing."""

import numpy as np
import pytest

from preprocessing.image_processor import preprocess_rgb


def test_output_shape():
    image = np.zeros((480, 640, 3), dtype=np.uint8)

    result = preprocess_rgb(image)

    assert result.shape == (3, 336, 448)


def test_output_dtype():
    image = np.zeros((480, 640, 3), dtype=np.uint8)

    result = preprocess_rgb(image)

    assert result.dtype == np.float32


def test_normalization_range():
    image = np.full((480, 640, 3), 128, dtype=np.uint8)

    result = preprocess_rgb(image)

    assert result.min() >= 0.0
    assert result.max() <= 1.0
    assert np.allclose(result, 128.0 / 255.0)


def test_rgb_channel_order():
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    image[:, :, 0] = 255
    image[:, :, 1] = 128
    image[:, :, 2] = 0

    result = preprocess_rgb(image)

    assert np.allclose(result[0], 1.0)
    assert np.allclose(result[1], 128.0 / 255.0)
    assert np.allclose(result[2], 0.0)


def test_invalid_image_shape():
    image = np.zeros((480, 640), dtype=np.uint8)

    with pytest.raises(ValueError):
        preprocess_rgb(image)


def test_invalid_image_dtype():
    image = np.zeros((480, 640, 3), dtype=np.float32)

    with pytest.raises(TypeError):
        preprocess_rgb(image)


def test_invalid_input_type():
    with pytest.raises(TypeError):
        preprocess_rgb("invalid image")
