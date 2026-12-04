"""End-to-end inference pipeline for uploaded images and webcam frames."""

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
from PIL import Image

from .config import InferenceConfig, load_inference_config
from .postprocessing import Detection, extract_detections
from .predictor import YOLOPredictor
from .preprocessing import ColorOrder, prepare_image


@dataclass
class InferenceOutput:
    """Consistent output returned for both image and frame inference."""

    raw_result: Any
    detections: list[Detection]
    annotated_image: np.ndarray
    inference_time_ms: float

    @property
    def primary_detection(self) -> Detection | None:
        if not self.detections:
            return None
        return max(self.detections, key=lambda detection: detection.confidence)


class InferencePipeline:
    """Run validation, preprocessing, prediction, and postprocessing."""

    def __init__(
        self,
        config: InferenceConfig | None = None,
        predictor: YOLOPredictor | None = None,
    ) -> None:
        self.config = config or load_inference_config()
        self.predictor = predictor or YOLOPredictor(self.config)

    def run(
        self,
        source: Image.Image | np.ndarray,
        *,
        input_format: ColorOrder = "RGB",
        confidence: float | None = None,
        image_size: int | None = None,
        augment: bool = False,
    ) -> InferenceOutput:
        """Process an image/frame with optional resolution and TTA overrides.

        Use input_format='RGB' for RGB arrays and input_format='BGR' for
        OpenCV/WebRTC frames. PIL images are always interpreted as RGB.
        """
        image_bgr = prepare_image(source, color_order=input_format)

        start_time = perf_counter()
        raw_result = self.predictor.predict(
            image_bgr=image_bgr,
            confidence=confidence,
            image_size=image_size,
            augment=augment,
        )
        inference_time_ms = (perf_counter() - start_time) * 1000

        detections = extract_detections(raw_result)
        annotated_image = raw_result.plot()

        return InferenceOutput(
            raw_result=raw_result,
            detections=detections,
            annotated_image=annotated_image,
            inference_time_ms=inference_time_ms,
        )
