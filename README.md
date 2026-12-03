# ASL Alphabet Recognition with YOLO11

A computer vision project focused on detecting static American Sign Language (ASL) hand gestures and identifying the letter represented in an image or webcam frame.

The project uses **YOLO11** for hand-gesture detection. The current work is centered on preparing and validating the dataset, then building a reliable training and evaluation workflow before adding the inference interface.

> **Project status:** In development. The repository structure and configuration files are in place; dataset analysis, model training, evaluation, and the application are still being developed.

## Project Scope

The first version targets the **24 static letters** of the ASL alphabet. The letters **J** and **Z** are not included in this phase because their signs involve movement.

The intended system will:

- Detect a hand sign in an image.
- Predict the corresponding ASL letter.
- Return a confidence score with each detection.
- Support image input and, as a later stage, live webcam input.

This version is limited to isolated alphabet signs. It does not aim to translate words, sentences, or continuous signing.

## Model and Tools

| Tool | Role |
| --- | --- |
| Python | Main development language |
| PyTorch | Deep learning framework used by the YOLO ecosystem |
| YOLO11 | Hand-gesture object detection |
| Ultralytics | Model training, validation, and prediction |
| OpenCV | Image handling and webcam processing |
| NumPy / Pandas | Data inspection and processing |
| Matplotlib | Dataset visualization |
| Streamlit | Planned interface for image and webcam input |
| Jupyter Notebook | Dataset exploration and experiments |
| Pytest | Planned tests |

## Repository Layout

```text
sign-language/
├── app/
│   └── streamlit_app.py
│
├── configs/
│   ├── data.yaml
│   ├── train.yaml
│   └── interface.yaml
│
├── data/
│   ├── raw/
│   │   ├── train/
│   │   │   ├── images/
│   │   │   └── labels/
│   │   ├── valid/
│   │   │   ├── images/
│   │   │   └── labels/
│   │   ├── test/
│   │   │   ├── images/
│   │   │   └── labels/
│   │   └── data.yaml
│   └── processed/
│
├── docs/
├── models/
│   └── README.md
│
├── notebooks/
│   ├── EDA.ipynb
│   └── experiments.ipynb
│
├── runs/
├── scripts/
│   ├── check_dataset.py
│   ├── train.py
│   ├── validate.py
│   ├── webcam.py
│   └── test.py
│
├── src/
│   └── signlang/
│       ├── config.py
│       ├── data.py
│       ├── preprocess.py
│       ├── detector.py
│       ├── predictor.py
│       ├── evaluation.py
│       └── utils.py
│
├── tests/
│   ├── test_labels.py
│   └── test_predictor.py
│
├── requirements.txt
└── README.md
```

The folders and files provide the project layout. Some modules are currently placeholders and will be implemented as development progresses.

## Dataset

The dataset is organized in the YOLO object-detection format and is kept locally under `data/raw/`. It is not included in the repository.

Each split follows the same layout:

```text
train/   valid/   test/
├── images/
└── labels/
```

Each image has a corresponding text annotation. A YOLO annotation line follows this format:

```text
class_id x_center y_center width height
```

The bounding-box coordinates are normalized relative to the image dimensions.

### Dataset configuration

The project-level dataset configuration is stored in `configs/data.yaml`. It defines the dataset root and the image directories used for training, validation, and testing.

The original dataset metadata reports **26 classes**, while the first project phase is intended to cover **24 static ASL letters**. The class IDs and their exact letter mapping must be checked against the annotation files before training. Until that check is complete, the class mapping should not be assumed.

Keep the original dataset in `data/raw/`. Any cleaning, conversion, or other derived files should go in `data/processed/` so the source data remains unchanged.

## Configuration Files

| File | Purpose |
| --- | --- |
| `configs/data.yaml` | Dataset paths and class metadata |
| `configs/train.yaml` | YOLO11 model and training settings |
| `configs/interface.yaml` | Planned prediction and application settings |

These YAML files store settings; they do not run training or start the application by themselves.

## Development Plan

Work is planned in the following order:

1. **Dataset inspection** — check the directory structure, image-label pairs, annotation validity, class distribution, and class-ID mapping.
2. **Exploratory data analysis** — visualize samples and bounding boxes, inspect image sizes, and identify dataset issues.
3. **Model training** — train a YOLO11 model using the verified dataset configuration.
4. **Evaluation** — measure detection performance on the validation and test splits.
5. **Inference** — run predictions on individual images, then add webcam support.
6. **Application** — connect the trained model to a Streamlit interface.

## Evaluation

The model will be assessed using detection metrics provided by the Ultralytics validation workflow, including:

- Precision
- Recall
- mAP@50
- mAP@50-95
- Per-class performance

Inference speed may also be measured when webcam support is added. Results will be documented here after experiments have been completed; no performance figures are reported yet.

## Setup

Clone the repository:

```bash
git clone https://github.com/abdo12223/sign-language.git
cd sign-language
```

Create and activate a virtual environment.

**Linux (Ubuntu / Fedora):**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**

```powershell
py -m venv .venv
.venv\\Scripts\\Activate.ps1
```

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the project dependencies after they have been added to `requirements.txt`:

```bash
pip install -r requirements.txt
```

For GPU training, install a PyTorch build compatible with your CUDA version by following the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

> The dependency list and runnable commands will be finalized alongside the training and inference scripts. The current repository is still under development.

## Current Limitations

- Only static alphabet signs are in scope for the first version.
- J and Z are excluded from the initial 24-letter scope.
- The dataset's reported class count and the intended 24-letter mapping still need to be reconciled.
- Recognition of full words, sentences, and dynamic signs is outside the current scope.
- Model accuracy and real-time performance have not yet been measured.

## Future Work

- Complete dataset validation and document the class mapping.
- Train and evaluate the YOLO11 model.
- Test predictions under different lighting, backgrounds, and hand positions.
- Add image and webcam inference.
- Build the Streamlit interface.
- Explore dynamic sign recognition as a separate extension.

---

**Built with Python, PyTorch, and YOLO11.**
