"""YOLO model loading and prediction."""

from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
from ultralytics import YOLO

from .config import InferenceConfig


class YOLOPredictor:
    """Lazy-loaded YOLO predictor shared by image and frame inputs."""

    def __init__(self, config: InferenceConfig) -> None:
        self.config = config
        self._model: YOLO | None = None
        self._lock = Lock()

    def _load_model(self) -> YOLO:
        if self._model is None:
            weights_path = Path(self.config.weights_path)
            if not weights_path.is_file():
                raise FileNotFoundError(
                    f"Trained model weights not found: {weights_path}"
                )
            self._model = YOLO(str(weights_path))
        return self._model

    def predict(
        self,
        image_bgr: np.ndarray,
        confidence: float | None = None,
        image_size: int | None = None,
        augment: bool = False,
    ) -> Any:
        """Run one prediction, optionally overriding image size and TTA."""
        confidence = (
            self.config.confidence if confidence is None else float(confidence)
        )
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("Confidence must be between 0 and 1.")

        selected_image_size = (
            self.config.image_size if image_size is None else int(image_size)
        )
        if selected_image_size <= 0:
            raise ValueError("image_size must be a positive integer.")

        predict_options: dict[str, Any] = {
            "source": image_bgr,
            "imgsz": selected_image_size,
            "conf": confidence,
            "iou": self.config.iou,
            "max_det": self.config.max_detections,
            "augment": bool(augment),
            "verbose": False,
        }
        if self.config.device is not None:
            predict_options["device"] = self.config.device

        with self._lock:
            model = self._load_model()
            results = model.predict(**predict_options)

        if not results:
            raise RuntimeError("YOLO returned no prediction result.")

        return results[0]
