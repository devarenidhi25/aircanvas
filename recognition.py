#!/usr/bin/env python3
"""
recognition.py - Geometric shape recognition and optional TrOCR handwriting recognition for AirCanvas.
"""

import cv2
import numpy as np
import queue
import threading
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any

class ShapeRecognizer:
    @staticmethod
    def recognize_shape(
        canvas: np.ndarray,
        bbox: Tuple[int, int, int, int],
        stroke_points: Optional[List[Tuple[int, int]]] = None,
    ) -> str:
        """
        Recognize a shape from its stroke path when available, otherwise from a raster ROI.
        Small endpoint gaps and minor tracing bumps are tolerated; ambiguous outlines
        return Unknown instead of being forced into a likely-wrong category.
        """
        x_min, y_min, x_max, y_max = bbox
        if x_max <= x_min or y_max <= y_min:
            return "Unknown"

        if stroke_points:
            return ShapeRecognizer._recognize_stroke(stroke_points)

        # Crop region of interest from canvas
        roi = canvas[max(0, y_min-10):min(canvas.shape[0], y_max+10),
                     max(0, x_min-10):min(canvas.shape[1], x_max+10)]
        if roi.size == 0:
            return "Unknown"

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
        # Bridge small gaps caused by hand tracking while leaving larger missing
        # sections open and therefore low-confidence.
        thresh = cv2.morphologyEx(
            thresh,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        )

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return "Unknown"

        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        if area < 200:
            return "Unknown"

        perimeter = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * perimeter, True)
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

        hull_approx = cv2.approxPolyDP(hull, 0.04 * cv2.arcLength(hull, True), True)
        hull_vertices = len(hull_approx)

        # Rounded outlines can collapse to a four-point hull after rasterization.
        # Test roundness first so a circle is not mistaken for a square.
        if circularity > 0.84 and 0.72 <= aspect_ratio <= 1.38 and hull_vertices >= 4:
            return "Circle"
        if hull_vertices == 3 and solidity > 0.75:
            return "Triangle"
        elif hull_vertices == 4 and solidity > 0.75:
            if 0.78 <= aspect_ratio <= 1.28:
                return "Square"
            return "Rectangle"
        elif vertices >= 8 and solidity < 0.78:
            if circularity < 0.52:
                return "Star"
            elif circularity > 0.52:
                return "Heart"
        return "Unknown"

    @staticmethod
    def _recognize_stroke(stroke_points: List[Tuple[int, int]]) -> str:
        points = np.asarray(stroke_points, dtype=np.float32).reshape(-1, 2)
        if len(points) < 8:
            return "Unknown"

        # Drop nearly duplicate samples from a hand held still.
        filtered = [points[0]]
        for point in points[1:]:
            if np.linalg.norm(point - filtered[-1]) >= 2.0:
                filtered.append(point)
        points = np.asarray(filtered, dtype=np.float32)
        if len(points) < 8:
            return "Unknown"

        x_min, y_min = points.min(axis=0)
        x_max, y_max = points.max(axis=0)
        width = float(x_max - x_min)
        height = float(y_max - y_min)
        diagonal = float(np.hypot(width, height))
        if diagonal < 24:
            return "Unknown"

        endpoint_gap = float(np.linalg.norm(points[0] - points[-1]))
        if endpoint_gap > max(12.0, diagonal * 0.16):
            return "Unknown"

        contour = np.round(points).astype(np.int32).reshape(-1, 1, 2)
        perimeter = cv2.arcLength(contour, False) + endpoint_gap
        if perimeter <= 0:
            return "Unknown"
        closed_points = np.vstack([points, points[0]])
        closed_contour = np.round(closed_points).astype(np.int32).reshape(-1, 1, 2)
        approx = cv2.approxPolyDP(closed_contour, max(3.0, 0.035 * perimeter), True)
        vertices = len(approx)

        hull = cv2.convexHull(closed_contour)
        hull_perimeter = cv2.arcLength(hull, True)
        hull_approx = cv2.approxPolyDP(hull, max(3.0, 0.035 * hull_perimeter), True)
        hull_vertices = len(hull_approx)
        area = cv2.contourArea(closed_contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0.0
        aspect_ratio = width / height if height > 0 else 1.0
        circularity = (4.0 * np.pi * area) / (perimeter * perimeter)

        # The convex hull suppresses small bumps and retraced marks while the
        # original path vertex count distinguishes concave stars and hearts.
        # Circle check must precede the four-corner hull test: rough hand circles
        # often have a nearly square convex hull.
        if circularity > 0.72 and 0.72 <= aspect_ratio <= 1.38 and hull_vertices >= 5:
            return "Circle"
        if hull_vertices == 3 and vertices <= 8 and solidity > 0.50:
            return "Triangle"
        if hull_vertices == 4 and vertices <= 9 and solidity > 0.55:
            return "Square" if 0.78 <= aspect_ratio <= 1.28 else "Rectangle"
        if vertices >= 8 and hull_vertices in (4, 5, 6) and solidity < 0.76:
            return "Star" if circularity < 0.52 else "Heart"
        return "Unknown"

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

            # Limiting Torch threads avoids OCR saturating every CPU core while
            # the real-time camera loop is active.
            torch.set_num_threads(2)
            print(f"[INFO] Loading TrOCR model ({self.model_name})...")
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


class HandwritingWorker:
    """Run OCR model loading and inference off the real-time camera/UI thread."""

    def __init__(self, recognizer: Optional[HandwritingRecognizer] = None):
        self.recognizer = recognizer or HandwritingRecognizer()
        self._jobs = queue.Queue()
        self._results = queue.Queue()
        self._lock = threading.Lock()
        self._status = "Not loaded"
        self._busy = False
        self._thread = threading.Thread(target=self._run, name="AirCanvas-OCR", daemon=True)
        self._thread.start()

    @property
    def status(self) -> str:
        with self._lock:
            return self._status

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._busy

    def load_async(self) -> None:
        with self._lock:
            if self._status != "Not loaded":
                return
            self._status = "Loading OCR model..."
        self._jobs.put(("load", None, None))

    def submit(self, canvas: np.ndarray, bbox: Tuple[int, int, int, int]) -> bool:
        with self._lock:
            if self._busy:
                return False
            self._busy = True
            self._status = "Recognizing..."
        self._jobs.put(("recognize", canvas.copy(), bbox))
        return True

    def poll(self):
        try:
            result = self._results.get_nowait()
        except queue.Empty:
            return None
        with self._lock:
            self._busy = False
            failed = result[1].startswith(("[OCR Unavailable", "[Recognition Error"))
            self._status = "OCR unavailable" if failed else "Ready"
        return result

    def _run(self):
        while True:
            action, canvas, bbox = self._jobs.get()
            if action == "load":
                ok = self.recognizer.load_model()
                with self._lock:
                    self._status = "Ready" if ok else "OCR unavailable"
                continue
            if self.status == "Not loaded":
                self.recognizer.load_model()
            text = self.recognizer.recognize(canvas, bbox)
            self._results.put((bbox, text))
