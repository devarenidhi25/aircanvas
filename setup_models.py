#!/usr/bin/env python3
"""
Setup Models script for AirCanvas.
Downloads the MediaPipe hand_landmarker.task model and optionally the TrOCR handwriting model.
"""

import os
import sys
import argparse
import urllib.request
from pathlib import Path

# MediaPipe Hand Landmarker model official URL
MEDIAPIPE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_FILENAME = "hand_landmarker.task"

def download_mediapipe_model(models_dir: Path) -> bool:
    model_path = models_dir / MODEL_FILENAME
    if model_path.exists():
        print(f"[INFO] MediaPipe model already exists at: {model_path}")
        return True

    print(f"[INFO] Downloading MediaPipe Hand Landmarker model from Google Storage...")
    print(f"[INFO] URL: {MEDIAPIPE_MODEL_URL}")

    try:
        models_dir.mkdir(parents=True, exist_ok=True)

        def reporthook(blocknum, blocksize, totalsize):
            readsofar = blocknum * blocksize
            if totalsize > 0:
                percent = readsofar * 100 / totalsize
                sys.stdout.write(f"\rDownloading... {percent:.2f}% ({readsofar / (1024*1024):.2f} MB)")
                sys.stdout.flush()
            else:
                sys.stdout.write(f"\rDownloading... {readsofar / (1024*1024):.2f} MB")
                sys.stdout.flush()

        urllib.request.urlretrieve(MEDIAPIPE_MODEL_URL, model_path, reporthook)
        print("\n[INFO] MediaPipe model downloaded successfully.")
        return True
    except Exception as e:
        print(f"\n[ERROR] Failed to download MediaPipe model: {e}")
        print("[ERROR] Please check your internet connection or download hand_landmarker.task manually.")
        return False

def download_ocr_model() -> bool:
    print("[INFO] Checking / Downloading TrOCR handwriting model ('microsoft/trocr-small-handwritten')...")
    try:
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        model_name = "microsoft/trocr-small-handwritten"
        print("[INFO] Downloading processor...")
        TrOCRProcessor.from_pretrained(model_name)
        print("[INFO] Downloading model...")
        VisionEncoderDecoderModel.from_pretrained(model_name)
        print("[INFO] TrOCR model cached successfully.")
        return True
    except ImportError:
        print("[ERROR] Transformers or PyTorch not installed. Please install requirements-ocr.txt first.")
        return False
    except Exception as e:
        print(f"[ERROR] Failed to download TrOCR model: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Setup models for AirCanvas.")
    parser.add_argument("--ocr", action="store_true", help="Also download/cache the TrOCR handwriting model.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    models_dir = project_root / "models"

    print("=== AirCanvas Model Setup ===")
    success = download_mediapipe_model(models_dir)

    if args.ocr:
        success = download_ocr_model() and success

    if success:
        print("[INFO] Setup complete!")
    else:
        print("[WARNING] Setup completed with some errors.")
        sys.exit(1)

if __name__ == "__main__":
    main()
