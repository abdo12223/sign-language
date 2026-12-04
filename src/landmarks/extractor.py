"""Extract normalized 3D hand landmarks with the MediaPipe Tasks API."""

from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


def download_model(model_path: str | Path) -> Path:
    """Download the hand-landmarker model when it is not available locally."""
    model_path = Path(model_path)
    if not model_path.is_file():
        model_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading MediaPipe model to {model_path} ...")
        urlretrieve(MODEL_URL, model_path)
    return model_path


def normalize_landmarks(landmarks) -> np.ndarray:
    """Convert 21 landmarks to 63 wrist-relative, scale-normalized features."""
    points = np.array([[point.x, point.y, point.z] for point in landmarks], dtype=np.float32)
    points -= points[0]
    palm_scale = np.linalg.norm(points[9, :2])
    if palm_scale < 1e-6:
        raise ValueError("Invalid hand landmarks: palm scale is zero.")
    points /= palm_scale
    return points.reshape(-1)


class HandLandmarkExtractor:
    """Run MediaPipe HandLandmarker on RGB image crops."""

    def __init__(self, model_path: str | Path = "models/hand_landmarker.task"):
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        self._mp = mp
        self.model_path = download_model(model_path)
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def extract(self, image_rgb: np.ndarray) -> np.ndarray | None:
        """Return 63 features, or None when no hand is detected."""
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("Expected an RGB image with shape (height, width, 3).")
        image_rgb = np.ascontiguousarray(image_rgb, dtype=np.uint8)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=image_rgb)
        result = self._landmarker.detect(image)
        if not result.hand_landmarks:
            return None
        return normalize_landmarks(result.hand_landmarks[0])

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
