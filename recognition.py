#!/usr/bin/env python3
"""
recognition.py - Geometric shape recognition and optional TrOCR handwriting recognition for AirCanvas.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any

class ShapeRecognizer:
    @staticmethod
    def recognize_shape(canvas: np.ndarray, bbox: Tuple[int, int, int, int]) -> str:
        """
        Recognize shape from canvas within bounding box (x_min, y_min, x_max, y_max).
        Supported shapes: Circle, Square, Rectangle, Triangle, Star, Heart.
        """
        x_min, y_min, x_max, y_max = bbox
        if x_max <= x_min or y_max <= y_min:
            return "Unknown"

        # Crop region of interest from canvas
        roi = canvas[max(0, y_min-10):min(canvas.shape[0], y_max+10),
                     max(0, x_min-10):min(canvas.shape[1], x_max+10)]
        if roi.size == 0:
            return "Unknown"

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return "Unknown"

        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        if area < 200:
            return "Unknown"

        perimeter = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.025 * perimeter, True)
        vertices = len(approx)

        # Bounding rect metrics
        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = float(w) / h if h > 0 else 1.0
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity = float(area) / hull_area if hull_area > 0 else 1.0
        extent = float(area) / (w * h) if (w * h) > 0 else 1.0

        # Circularity
        circularity = (4 * np.pi * area) / (perimeter * perimeter) if perimeter > 0 else 0

        # Decision heuristics (prioritize polygons/vertices before strict circle circularity)
        if vertices == 3:
            return "Triangle"
        elif vertices == 4:
            if 0.8 <= aspect_ratio <= 1.25 and 0.75 <= extent <= 1.0:
                return "Square"
            else:
                return "Rectangle"
        elif circularity > 0.82 and vertices > 5:
            return "Circle"
        elif vertices >= 7 and solidity < 0.85:
            if circularity < 0.5:
                return "Star"
            else:
                return "Heart"
        elif solidity < 0.75:
            return "Star"
        else:
            if 0.82 <= aspect_ratio <= 1.2 and circularity > 0.75:
                return "Circle"
            return "Rectangle"

class HandwritingRecognizer:
    def __init__(self):
        self.model = None
        self.processor = None
        self.model_name = "microsoft/trocr-small-handwritten"
        self._loaded = False

    def load_model(self) -> bool:
        if self._loaded:
            return self.model is not None

        self._loaded = True
        try:
            import torch
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel

            print(f"[INFO] Lazily loading TrOCR model ({self.model_name})...")
            self.processor = TrOCRProcessor.from_pretrained(self.model_name)
            self.model = VisionEncoderDecoderModel.from_pretrained(self.model_name)
            self.model.eval()
            print("[INFO] TrOCR model loaded successfully.")
            return True
        except ImportError:
            print("[WARNING] PyTorch or Transformers not installed. OCR unavailable.")
            return False
        except Exception as e:
            print(f"[WARNING] Could not load TrOCR model (offline/missing weights): {e}")
            return False

    def recognize(self, canvas: np.ndarray, bbox: Tuple[int, int, int, int]) -> str:
        """
        Extract handwriting region, preprocess, and run TrOCR inference.
        """
        if not self.load_model():
            return "[OCR Unavailable - Install requirements-ocr.txt]"

        x_min, y_min, x_max, y_max = bbox
        if x_max <= x_min or y_max <= y_min:
            return ""

        pad = 15
        h, w, _ = canvas.shape
        x1 = max(0, x_min - pad)
        y1 = max(0, y_min - pad)
        x2 = min(w, x_max + pad)
        y2 = min(h, y_max + pad)

        roi = canvas[y1:y2, x1:x2]
        if roi.size == 0:
            return ""

        from PIL import Image
        roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(roi_rgb)

        try:
            import torch
            pixel_values = self.processor(images=pil_img, return_tensors="pt").pixel_values
            with torch.no_grad():
                generated_ids = self.model.generate(pixel_values)
            text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            return text.strip()
        except Exception as e:
            print(f"[ERROR] OCR inference failed: {e}")
            return "[Recognition Error]"
