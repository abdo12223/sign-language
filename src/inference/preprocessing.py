"""Input validation and color normalization for inference."""

from typing import Literal

import numpy as np
from PIL import Image, ImageOps

ColorOrder = Literal["RGB", "BGR"]


def prepare_image(
    image: Image.Image | np.ndarray,
    color_order: ColorOrder = "RGB",
) -> np.ndarray:
    """Return a validated, contiguous uint8 BGR image for Ultralytics.

    PIL images are EXIF-corrected and interpreted as RGB.
    NumPy arrays must explicitly declare whether their channels are RGB or BGR.
    """
    if isinstance(image, Image.Image):
        image = ImageOps.exif_transpose(image).convert("RGB")
        array = np.asarray(image)
        source_order = "RGB"
    elif isinstance(image, np.ndarray):
        array = image
        source_order = color_order.upper()
    else:
        raise TypeError("Input must be a PIL image or a NumPy array.")

    if source_order not in ("RGB", "BGR"):
        raise ValueError("color_order must be either 'RGB' or 'BGR'.")

    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("Input image must have shape (height, width, 3).")

    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError("Input image must not be empty.")

    if array.dtype != np.uint8:
        raise ValueError(
            f"Input image must use uint8 pixels, received {array.dtype}."
        )

    if source_order == "RGB":
        array = array[:, :, ::-1]

    return np.ascontiguousarray(array)
