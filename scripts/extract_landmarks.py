"""Extract MediaPipe features from YOLO-format train/valid/test datasets."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.landmarks import HandLandmarkExtractor

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_yolo_labels(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    """Read class_id, x_center, y_center, width, height from a YOLO label file."""
    if not label_path.is_file():
        return []
    rows = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        values = line.split()
        if len(values) != 5:
            continue
        class_id, x, y, width, height = values
        rows.append((int(float(class_id)), float(x), float(y), float(width), float(height)))
    return rows


def crop_box(image: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray | None:
    """Crop a normalized YOLO box from an image, with safe image boundaries."""
    height, width = image.shape[:2]
    x_center, y_center, box_width, box_height = box
    x1 = max(0, int((x_center - box_width / 2) * width))
    y1 = max(0, int((y_center - box_height / 2) * height))
    x2 = min(width, int((x_center + box_width / 2) * width))
    y2 = min(height, int((y_center + box_height / 2) * height))
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2]


def process_split(split_dir: Path, output_path: Path, extractor: HandLandmarkExtractor) -> None:
    image_dir = split_dir / "images"
    label_dir = split_dir / "labels"
    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(f"Expected images/ and labels/ inside {split_dir}")

    features, labels, sources = [], [], []
    skipped_no_hand = 0
    for image_path in sorted(image_dir.iterdir()):
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            print(f"Skipping unreadable image: {image_path}")
            continue
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        label_path = label_dir / f"{image_path.stem}.txt"
        for class_id, x, y, width, height in read_yolo_labels(label_path):
            crop = crop_box(image_rgb, (x, y, width, height))
            if crop is None:
                continue
            feature = extractor.extract(crop)
            if feature is None:
                skipped_no_hand += 1
                continue
            features.append(feature)
            labels.append(class_id)
            sources.append(str(image_path))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        X=np.asarray(features, dtype=np.float32).reshape(-1, 63),
        y=np.asarray(labels, dtype=np.int64),
        sources=np.asarray(sources),
    )
    print(
        f"{split_dir.name}: saved {len(labels)} samples; "
        f"no hand detected: {skipped_no_hand}; output: {output_path}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/landmarks"))
    parser.add_argument("--model", type=Path, default=Path("models/hand_landmarker.task"))
    args = parser.parse_args()

    with HandLandmarkExtractor(args.model) as extractor:
        for split in ("train", "valid", "test"):
            process_split(args.data / split, args.output / f"{split}.npz", extractor)


if __name__ == "__main__":
    main()
