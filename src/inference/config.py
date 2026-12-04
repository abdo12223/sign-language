"""Configuration loading for model inference."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT_DIR / "configs" / "inference.yaml"


@dataclass(frozen=True)
class InferenceConfig:
    weights_path: Path
    image_size: int = 416
    confidence: float = 0.40
    iou: float = 0.70
    max_detections: int = 300
    device: str | int | None = None


def load_inference_config(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> InferenceConfig:
    """Load inference settings and resolve model weights from the project root."""
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = ROOT_DIR / config_path

    if not config_path.is_file():
        raise FileNotFoundError(f"Inference config not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        raw: dict[str, Any] = yaml.safe_load(file) or {}

    model_settings = raw.get("model", {})
    prediction_settings = raw.get("prediction", {})

    weights_value = model_settings.get(
        "weights", "runs/sign_language_yolo11n/weights/best.pt"
    )
    weights_path = Path(weights_value)
    if not weights_path.is_absolute():
        weights_path = ROOT_DIR / weights_path

    image_size = int(model_settings.get("image_size", 416))
    confidence = float(prediction_settings.get("confidence", 0.40))
    iou = float(prediction_settings.get("iou", 0.70))
    max_detections = int(prediction_settings.get("max_detections", 300))
    device = prediction_settings.get("device")

    if image_size <= 0:
        raise ValueError("Inference image_size must be a positive integer.")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("Confidence must be between 0 and 1.")
    if not 0.0 <= iou <= 1.0:
        raise ValueError("IoU threshold must be between 0 and 1.")
    if max_detections <= 0:
        raise ValueError("max_detections must be a positive integer.")

    return InferenceConfig(
        weights_path=weights_path,
        image_size=image_size,
        confidence=confidence,
        iou=iou,
        max_detections=max_detections,
        device=device,
    )
