# AirCanvas – AI-Powered AR Drawing Canvas

AirCanvas is an interactive, lightweight desktop application that allows users to draw in the air using their hand gestures captured via a standard laptop webcam. Built with Python, OpenCV, MediaPipe, and PyTorch CPU, it provides a seamless augmented reality (AR) drawing experience complete with virtual toolbar interaction, smart shape recognition, and offline handwriting-to-text conversion.

---

## Features

- **Real-Time Hand Tracking:** Detects 21 3D hand landmarks using MediaPipe Hand Landmarker with cursor smoothing (Exponential Moving Average).
- **Air Drawing & Eraser:** Pinch thumb and index finger to draw freely; release to stop. Switch to eraser mode or change brush sizes on the fly.
- **Rich Color Palette:** Select from 10 vibrant colors including White, Black, Red, Pink, Purple, Blue, Cyan, Green, Yellow, and Orange.
- **Smart Shape Recognition:** Draw rough geometric shapes (Circle, Square, Rectangle, Triangle, Star, Heart) and convert them into clean, symmetrical vector shapes.
- **Handwriting-to-Text Recognition:** Convert air-written handwriting into digital text using the pretrained Hugging Face TrOCR model (`microsoft/trocr-small-handwritten`) with CPU-only inference.
- **Undo / Redo & Save:** Maintain bounded drawing history, clear canvas, and save artwork as timestamped PNG images.
- **Virtual Toolbar:** Fully interactive on-screen toolbar operable entirely via hand gestures without requiring a physical mouse.

---

## Project Structure

```text
AirCanvas/
│
├── main.py
├── hand_tracker.py
├── gestures.py
├── canvas.py
├── recognition.py
├── ui.py
│
├── models/
│   └── hand_landmarker.task
│
├── outputs/
│
├── tests/
│   ├── test_gestures.py
│   ├── test_canvas.py
│   └── test_recognition.py
│
├── setup_models.py
├── requirements.txt
├── requirements-ocr.txt
└── README.md
```

---

## Installation & Setup Instructions

### 1. Conda Environment
Open your Anaconda Prompt and run:
```bash
conda create -n aircanvas python=3.11 -y
conda activate aircanvas
```

### 2. Install Core Dependencies
Install OpenCV, MediaPipe, NumPy, and Pillow:
```bash
python -m pip install -r requirements.txt
```

### 3. Download MediaPipe Hand Landmarker Model
Download the required hand landmark model using the setup script:
```bash
python setup_models.py
```

---

## Optional Handwriting Recognition (OCR) Setup

If you want to use handwriting-to-text conversion:

### 1. Install CPU-Only PyTorch
```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 2. Install OCR Dependencies
```bash
python -m pip install -r requirements-ocr.txt
```

### 3. Download TrOCR Model
```bash
python setup_models.py --ocr
```

---

## Running the Application

Launch AirCanvas:
```bash
python main.py
```

---

## Running Automated Tests

Run unit tests for gestures, canvas history, and shape recognition:
```bash
python -m unittest discover -s tests -v
```

---

## Gesture Controls & Keyboard Shortcuts

| Gesture / Shortcut | Action |
| :--- | :--- |
| **Index Finger Movement** | Move virtual cursor |
| **Thumb-Index Pinch** | Start drawing / Click toolbar button |
| **Release Pinch** | Stop drawing |
| **Q or Esc** | Quit application |
| **P** | Pen mode |
| **G** | Shape mode |
| **T** | Text mode |
| **E** | Eraser mode |
| **C** | Clear canvas |
| **Z / Y** | Undo / Redo |
| **S** | Save drawing to PNG |
| **Enter** | Convert shape or recognize handwriting |
| **L** | Toggle hand landmarks visualization |
| **+ / -** | Increase / Decrease brush thickness |

---

## Troubleshooting (Windows)

- **Webcam Access Error:** Ensure no other application (like Zoom or Teams) is locking your webcam. Try changing camera index in `main.py` if you have multiple cameras.
- **Model Download Issues:** If automatic download fails, download `hand_landmarker.task` from Google Storage and place it in the `models/` folder.
- **Performance Optimization:** AirCanvas runs entirely on CPU. Ensure background resource-heavy applications are closed for optimal frame rates.
