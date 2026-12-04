# MediaPipe landmark experiment

This experiment adds a separate feature-extraction and classification path. It does not modify the existing YOLO inference pipeline.

## Pipeline

1. Read the existing YOLO-format labels for each image.
2. Crop each annotated hand box.
3. Run MediaPipe Hand Landmarker on the crop.
4. Convert the 21 hand landmarks into 63 wrist-relative, palm-scale-normalized values.
5. Save one compressed file per split (train, valid, test).
6. Train a small PyTorch MLP classifier using the extracted features.

The saved arrays contain X (samples x 63), y (class IDs from the existing YOLO labels), and sources (source image paths).

## Install

Install the optional dependency:

    pip install -r requirements-mediapipe.txt

The MediaPipe Tasks API downloads the official hand-landmarker model to models/hand_landmarker.task on the first run. The model file is not committed to Git.

## Extract features

Run from the repository root:

    python -m scripts.extract_landmarks --data data/raw --output data/processed/landmarks

Expected dataset layout:

    data/raw/
    ├── train/{images,labels}/
    ├── valid/{images,labels}/
    └── test/{images,labels}/

Images without matching labels, invalid boxes, and crops where MediaPipe finds no hand are skipped. The script reports saved samples and failed hand detections per split.

## Train the classifier

    python -m scripts.train_landmark_classifier --data data/processed/landmarks

The best checkpoint is saved to runs/mediapipe_landmarks/best.pt. Validation accuracy selects the checkpoint; test accuracy is printed only after training.

## Important notes

- Run extraction on the original dataset splits. Do not merge or reshuffle them.
- This experiment uses the annotated YOLO bounding boxes to isolate hands.
- J and Z are motion-based signs; this single-image feature extractor does not model motion.
- This is an experiment, not a guaranteed accuracy improvement. Compare its validation/test results with the existing YOLO baseline before integrating it into the application.
