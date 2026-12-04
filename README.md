# ASL Alphabet Recognition with YOLO11

A computer vision project that detects hand signs and identifies ASL alphabet classes from images and webcam frames.

## Current model

- Architecture: YOLO11n
- Task: object detection
- Number of classes: 26
- Training image size: 416
- Training run: 50 epochs
- Best weights: `runs/sign_language_yolo11n/weights/best.pt`

The class IDs and labels in `configs/data.yaml` follow the mapping stored in the dataset YAML used for training. This project currently contains all 26 dataset classes, including J and Z. J and Z involve motion in ASL, so their inclusion in this frame-based detector does not mean that continuous movement is modeled.

## Inference

Uploaded images and webcam frames use the same pipeline in `src/inference/`.

```text
src/
└── inference/
    ├── __init__.py
    ├── config.py
    ├── preprocessing.py
    ├── predictor.py
    ├── postprocessing.py
    └── pipeline.py
```

- `preprocessing.py` validates image dimensions, channels, and dtype, applies EXIF orientation for PIL images, and converts inputs to contiguous BGR arrays.
- `predictor.py` loads the trained YOLO weights once and runs prediction with a shared lock.
- `postprocessing.py` converts detections into a consistent Python structure.
- `pipeline.py` connects preprocessing, inference, and postprocessing for both images and frames.
- Ultralytics handles its internal resize/letterbox, tensor conversion, and normalization. The application does not duplicate those operations.

Inference settings are centralized in `configs/inference.yaml`. The image size is set to 416 to match the actual training and evaluation run recorded in `runs/sign_language_yolo11n/args.yaml`.

## Run the application

From the repository root, activate your environment and install dependencies:

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The trained weights must exist at `runs/sign_language_yolo11n/weights/best.pt`.

## Project structure

```text
app/                 Streamlit application
configs/             Dataset, training, and inference settings
data/                Dataset files
docs/                Project documentation and figures
models/              Model notes
notebooks/           Data analysis and experiments
runs/                Training and evaluation outputs
scripts/             Dataset, training, validation, and webcam scripts
src/inference/       Shared image/frame inference pipeline
tests/               Automated tests
```

## Scope and limitations

This version performs detection on individual images or individual video frames. It does not yet perform temporal recognition or translate continuous signing into words and sentences. A temporal smoothing or tracking stage can be added later for webcam presentation, separately from the per-frame model prediction.

## MediaPipe landmark experiment

A separate experimental path extracts 21 hand landmarks (63 normalized values) from the existing YOLO annotation boxes and trains a small PyTorch classifier. It does not change the current YOLO application pipeline. See [the setup and usage guide](docs/mediapipe_landmarks.md).
