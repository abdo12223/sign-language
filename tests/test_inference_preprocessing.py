import numpy as np
import pytest
from PIL import Image

from src.inference.preprocessing import prepare_image


def test_rgb_array_is_converted_to_bgr():
    rgb = np.array([[[255, 0, 0], [0, 0, 255]]], dtype=np.uint8)

    result = prepare_image(rgb, color_order="RGB")

    assert result.dtype == np.uint8
    assert result.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(
        result,
        np.array([[[0, 0, 255], [255, 0, 0]]], dtype=np.uint8),
    )


def test_bgr_array_keeps_channel_order():
    bgr = np.array([[[10, 20, 30]]], dtype=np.uint8)

    result = prepare_image(bgr, color_order="BGR")

    np.testing.assert_array_equal(result, bgr)


def test_pil_image_is_converted_from_rgb_to_bgr():
    image = Image.new("RGB", (1, 1), (255, 0, 0))

    result = prepare_image(image)

    np.testing.assert_array_equal(
        result,
        np.array([[[0, 0, 255]]], dtype=np.uint8),
    )


def test_rejects_invalid_image_shape():
    with pytest.raises(ValueError):
        prepare_image(np.zeros((10, 10), dtype=np.uint8))


def test_rejects_non_uint8_images():
    with pytest.raises(ValueError):
        prepare_image(np.zeros((10, 10, 3), dtype=np.float32))


def test_rejects_invalid_color_order():
    with pytest.raises(ValueError):
        prepare_image(np.zeros((2, 2, 3), dtype=np.uint8), color_order="GRAY")
