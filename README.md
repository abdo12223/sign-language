#  ASL Alphabet Recognition | YOLO11

<p align="center">
  **Real-Time American Sign Language Alphabet Detection**
  <br>
  An object detection system that recognizes static ASL hand gestures using YOLO11.
</p>

<p align="center">
  ![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
  ![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange?logo=pytorch)
  ![YOLO11](https://img.shields.io/badge/Model-YOLO11-purple)
  ![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv)
  ![Status](https://img.shields.io/badge/Status-In%20Development-yellow)
</p>

---

## Overview

This project aims to build a real-time American Sign Language (ASL) alphabet recognition system using **YOLO11**.

The model detects hand gestures, identifies the corresponding alphabet letter, and provides a confidence score.

**Version 1 focuses on 24 static ASL letters**, excluding J and Z because they require movement.

## Features

- Hand detection using YOLO11.
- ASL alphabet classification (24 static letters).
- Custom dataset exploration and preparation.
- Transfer learning with pretrained YOLO11 weights.
- Model training and evaluation.
- Image-based prediction.
- Real-time webcam detection.
- Interactive application using Streamlit.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming |
| PyTorch | Deep Learning |
| YOLO11 | Object Detection |
| Ultralytics | Model training and inference |
| OpenCV | Image processing and webcam |
| NumPy & Pandas | Data processing |
| Matplotlib & Seaborn | Visualization |
| Scikit-learn | Evaluation metrics |
| Streamlit | User interface |
| Pytest | Testing |

## Project Structure

```text
sign-language/
│
├── configs/
│   └── data.yaml
│
├── data/
│   ├── raw/
│   ├── processed/
│ 
│
├── models/
│   └── weights/
│
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Training.ipynb
│   └── 03_Testing.ipynb
│
├── runs/
│
├── src/
│   └── sign_language/
│       ├── data/
│       ├── training/
│       ├── inference/
│       ├── utils/
│       └── config.py
│
├── tests/
│
├── README.md
├── requirements.txt
└── pyproject.toml
```

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/abdo12223/sign-language.git
cd sign-language
```

### 2. Create a Virtual Environment

Choose the instructions for your operating system.

#### Linux (Fedora / Ubuntu)

```bash
python3 -m venv .venv
source .venv/bin/activate
```

If `venv` is not installed on Ubuntu/Debian:

```bash
sudo apt install python3-venv
```

On Fedora, if needed:

```bash
sudo dnf install python3
```

#### Windows (PowerShell)

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate again:

```powershell
.venv\Scripts\Activate.ps1
```

#### Windows (Command Prompt)

```cmd
py -m venv .venv
.venv\Scripts\activate.bat
```

### 3. Install Dependencies

After activating the virtual environment, run:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Verify Installation

```bash
python -c "import torch, cv2, ultralytics; print('Environment is ready!')"
```

## Dataset

The project uses an annotated ASL alphabet dataset exported in YOLO-compatible format.

Each annotation contains:

- Class ID: The corresponding alphabet letter.
- X Center: Normalized horizontal center.
- Y Center: Normalized vertical center.
- Width: Normalized bounding box width.
- Height: Normalized bounding box height.

### Dataset Organization

```text
data/
├── raw/
│   └── asl_alphabet/
│       ├── train/
│       ├── valid/
│       ├── test/
│       └── data.yaml
│
├── processed/

```

The dataset is stored locally and is not included in this repository.

Configure dataset paths and class names in `configs/data.yaml`.

## Development Workflow

The project is organized into the following stages:

| Stage | Description |
|---|---|
| 01 - EDA | Explore images, labels, class distribution, and annotations. |
| 02 - Training | Train and fine-tune the YOLO11 model. |
| 03 - Testing | Evaluate model performance on unseen data. |
| 04 - Inference | Predict ASL letters from images and webcam streams. |
| 05 - Application | Build an interactive recognition interface. |

## Model Evaluation

The model will be evaluated using:

- Precision
- Recall
- F1-Score
- Confusion Matrix
- mAP@50
- mAP@50-95
- Inference Speed (FPS)

## Limitations

- Initial version supports static ASL alphabet gestures.
- J and Z are excluded because they require motion.
- Full words, sentences, and continuous sign language translation are outside the current scope.
- Initial detection is designed for one hand per frame.

## Future Improvements

- Improve generalization across different users and environments.
- Optimize real-time inference performance.
- Export the trained model to ONNX.
- Explore dynamic sign recognition.
- Extend the system beyond alphabet recognition.

## Project Goal

Build a practical real-time ASL alphabet recognition system that combines object detection and deep learning to make static sign recognition accessible through a webcam or image input.

---

<p align="center">
  **Built with Python, PyTorch & YOLO11**
</p>