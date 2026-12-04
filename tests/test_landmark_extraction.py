import numpy as np

from scripts.extract_landmarks import crop_box
from src.landmarks.extractor import normalize_landmarks


class Point:
    def __init__(self, x, y, z=0.0):
        self.x, self.y, self.z = x, y, z


def test_normalize_landmarks_returns_63_finite_features():
    points = [Point(index / 20, index / 30, index / 40) for index in range(21)]
    points[9] = Point(0.5, 0.5, 0.0)
    features = normalize_landmarks(points)
    assert features.shape == (63,)
    assert np.isfinite(features).all()
    assert np.allclose(features[:3], 0.0)


def test_crop_box_uses_image_boundaries():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    crop = crop_box(image, (0.5, 0.5, 0.5, 0.5))
    assert crop.shape == (50, 100, 3)


def test_crop_box_rejects_empty_box():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    assert crop_box(image, (0.5, 0.5, 0.0, 0.0)) is None
