"""Convert Ultralytics results into application-friendly detections."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Detection:
    class_id: int
    label: str
    confidence: float
    xyxy: tuple[float, float, float, float]


def extract_detections(result: Any) -> list[Detection]:
    """Extract class, confidence, and bounding-box data from a YOLO result."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []

    coordinates = boxes.xyxy.cpu().tolist()
    class_ids = boxes.cls.cpu().tolist()
    confidences = boxes.conf.cpu().tolist()
    names = result.names

    detections: list[Detection] = []
    for coordinates_row, class_value, confidence_value in zip(
        coordinates, class_ids, confidences
    ):
        class_id = int(class_value)
        if isinstance(names, dict):
            label = str(names.get(class_id, class_id))
        else:
            label = str(names[class_id])

        detections.append(
            Detection(
                class_id=class_id,
                label=label,
                confidence=float(confidence_value),
                xyxy=tuple(float(value) for value in coordinates_row),
            )
        )

    return detections
