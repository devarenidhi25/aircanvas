#!/usr/bin/env python3
"""
canvas.py - Drawing layer management, undo/redo, colors, shapes, text, and compositing for AirCanvas.
"""

import cv2
import math
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

# Color definitions (BGR format)
COLORS = {
    "White": (255, 255, 255),
    "Black": (0, 0, 0),
    "Red": (0, 0, 255),
    "Pink": (203, 192, 255),    # Light pink / magenta-ish
    "Purple": (255, 0, 143),    # Purple / violet
    "Blue": (255, 0, 0),
    "Cyan": (255, 255, 0),
    "Green": (0, 255, 0),
    "Yellow": (0, 255, 255),
    "Orange": (0, 165, 255)
}

BRUSH_SIZES = {
    "Thin": 3,
    "Medium": 8,
    "Thick": 16
}

class CanvasManager:
    def __init__(self, width: int = 1280, height: int = 720):
        self.width = width
        self.height = height

        # Create blank canvas (BGR) with white background (or black, but white canvas is standard drawing board)
        # Wait, let's make canvas white (255, 255, 255) so drawings show up clearly, or transparent overlay.
        # Wait! The prompt says: "Use a separate drawing layer and alpha mask or equivalent representation so that black drawings also render correctly."
        # Let's maintain a BGR canvas (default white) and an alpha/mask or action history list for robust undo/redo and black drawing support.
        self.canvas = np.ones((height, width, 3), dtype=np.uint8) * 255

        # Current drawing properties
        self.current_color_name = "Purple"
        self.current_color = COLORS[self.current_color_name]
        self.current_brush_size_name = "Medium"
        self.current_brush_size = BRUSH_SIZES[self.current_brush_size_name]
        self.is_eraser = False

        # Stroke tracking
        self.current_stroke: List[Tuple[int, int]] = []
        self._stroke_base_canvas: Optional[np.ndarray] = None
        self._stroke_is_eraser = False
        self._stroke_is_text = False
        self._stroke_brush_size = self.current_brush_size
        self.last_completed_stroke: List[Tuple[int, int]] = []
        self._last_stroke_base_canvas: Optional[np.ndarray] = None
        self._last_stroke_brush_size = self.current_brush_size
        self._last_stroke_is_eraser = False
        self._pending_text_strokes: List[Tuple[List[Tuple[int, int]], int]] = []

        # Undo / Redo history stored as snapshots or instruction lists
        # To be memory-efficient and reliable, store copies of the canvas or stroke commands.
        # Since canvas is 1280x720x3 (~2.7MB), a bounded history of 10-20 snapshots is very manageable in 8GB RAM.
        self.undo_stack: List[np.ndarray] = []
        self.redo_stack: List[np.ndarray] = []
        self.max_history = 15

        self._save_state_to_history()

    def _save_state_to_history(self):
        if len(self.undo_stack) >= self.max_history:
            self.undo_stack.pop(0)
        self.undo_stack.append(self.canvas.copy())
        self.redo_stack.clear()

    def set_color(self, color_name: str):
        if color_name in COLORS:
            self.current_color_name = color_name
            self.current_color = COLORS[color_name]
            self.is_eraser = False

    def set_brush_size(self, size_name: str):
        if size_name in BRUSH_SIZES:
            self.current_brush_size_name = size_name
            self.current_brush_size = BRUSH_SIZES[size_name]

    def toggle_eraser(self):
        self.is_eraser = not self.is_eraser

    def start_stroke(self, pt: Tuple[int, int], text_mode: bool = False):
        self.current_stroke = [pt]
        self._stroke_base_canvas = self.canvas.copy()
        self._stroke_is_eraser = self.is_eraser
        self._stroke_is_text = text_mode
        self._stroke_brush_size = self.current_brush_size

    def continue_stroke(self, pt: Tuple[int, int]):
        if not self.current_stroke:
            self.start_stroke(pt)
            return

        prev_pt = self.current_stroke[-1]
        self.current_stroke.append(pt)

        # Draw on canvas
        color = (255, 255, 255) if self.is_eraser else self.current_color
        thickness = self.current_brush_size * 2 if self.is_eraser else self.current_brush_size

        cv2.line(self.canvas, prev_pt, pt, color, thickness, cv2.LINE_AA)

    def end_stroke(self):
        if self.current_stroke:
            self.last_completed_stroke = self.current_stroke.copy()
            self._last_stroke_base_canvas = self._stroke_base_canvas
            self._last_stroke_brush_size = self._stroke_brush_size
            self._last_stroke_is_eraser = self._stroke_is_eraser
            if self._stroke_is_text and not self._stroke_is_eraser:
                self._pending_text_strokes.append((self.current_stroke.copy(), self._stroke_brush_size))
            self._save_state_to_history()
            self.current_stroke = []
            self._stroke_base_canvas = None

    def latest_stroke_bbox(self, padding: int = 0) -> Optional[Tuple[int, int, int, int]]:
        """Return the bounds of the most recently completed, non-eraser stroke."""
        if not self.last_completed_stroke or self._last_stroke_is_eraser:
            return None

        xs = [point[0] for point in self.last_completed_stroke]
        ys = [point[1] for point in self.last_completed_stroke]
        x_min = max(0, min(xs) - padding)
        y_min = max(0, min(ys) - padding)
        x_max = min(self.width - 1, max(xs) + padding)
        y_max = min(self.height - 1, max(ys) + padding)
        return x_min, y_min, x_max, y_max

    def latest_stroke_recognition_canvas(self) -> Optional[np.ndarray]:
        """Render only the latest stroke in black on white for shape recognition."""
        if not self.last_completed_stroke or self._last_stroke_is_eraser:
            return None

        stroke_canvas = np.full_like(self.canvas, 255)
        points = np.asarray(self.last_completed_stroke, dtype=np.int32)
        thickness = max(self._last_stroke_brush_size, 1)
        if len(points) == 1:
            cv2.circle(stroke_canvas, tuple(points[0]), max(1, thickness // 2), (0, 0, 0), -1, cv2.LINE_AA)
        else:
            cv2.polylines(stroke_canvas, [points], False, (0, 0, 0), thickness, cv2.LINE_AA)
        return stroke_canvas

    def text_recognition_input(self, padding: int = 12) -> Optional[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
        """Build an isolated white canvas and bounds for Text-mode strokes since last conversion."""
        if not self._pending_text_strokes:
            return None

        all_points = [point for points, _ in self._pending_text_strokes for point in points]
        x_min = max(0, min(point[0] for point in all_points) - padding)
        y_min = max(0, min(point[1] for point in all_points) - padding)
        x_max = min(self.width - 1, max(point[0] for point in all_points) + padding)
        y_max = min(self.height - 1, max(point[1] for point in all_points) + padding)

        text_canvas = np.full_like(self.canvas, 255)
        for points, brush_size in self._pending_text_strokes:
            stroke = np.asarray(points, dtype=np.int32)
            if len(stroke) == 1:
                cv2.circle(text_canvas, tuple(stroke[0]), max(1, brush_size // 2), (0, 0, 0), -1, cv2.LINE_AA)
            else:
                cv2.polylines(text_canvas, [stroke], False, (0, 0, 0), max(brush_size, 1), cv2.LINE_AA)
        return text_canvas, (x_min, y_min, x_max, y_max)

    def clear_text_recognition_input(self):
        """Start a new Text-mode recognition group."""
        self._pending_text_strokes.clear()

    def replace_latest_stroke_with_shape(self, shape_type: str, bbox: Tuple[int, int, int, int]):
        """Replace the most recent sketch with its recognized clean shape."""
        if not self.last_completed_stroke or self._last_stroke_base_canvas is None:
            return

        self.canvas = self._last_stroke_base_canvas.copy()
        # The sketch is the current history entry; make undo restore the canvas
        # from before that sketch, then let draw_shape save the clean result.
        if self.undo_stack:
            self.undo_stack[-1] = self.canvas.copy()
        self.draw_shape(shape_type, bbox)
        self.last_completed_stroke = []
        self._last_stroke_base_canvas = None

    def undo(self):
        if len(self.undo_stack) > 1:
            current = self.undo_stack.pop()
            self.redo_stack.append(current)
            self.canvas = self.undo_stack[-1].copy()
            self.last_completed_stroke = []
            self._last_stroke_base_canvas = None
            self.clear_text_recognition_input()

    def redo(self):
        if self.redo_stack:
            state = self.redo_stack.pop()
            self.undo_stack.append(state)
            self.canvas = state.copy()
            self.last_completed_stroke = []
            self._last_stroke_base_canvas = None
            self.clear_text_recognition_input()

    def clear(self):
        self.canvas[:] = (255, 255, 255)
        self.last_completed_stroke = []
        self._last_stroke_base_canvas = None
        self.clear_text_recognition_input()
        self._save_state_to_history()

    def draw_shape(self, shape_type: str, bbox: Tuple[int, int, int, int]):
        """
        Draw a clean geometric shape (Circle, Square, Rectangle, Triangle, Star, Heart)
        inside the bounding box (x_min, y_min, x_max, y_max).
        """
        x_min, y_min, x_max, y_max = bbox
        cx, cy = (x_min + x_max) // 2, (y_min + y_max) // 2
        w, h = max(x_max - x_min, 20), max(y_max - y_min, 20)
        radius = min(w, h) // 2

        color = self.current_color
        thickness = self.current_brush_size

        if shape_type == "Circle":
            cv2.circle(self.canvas, (cx, cy), radius, color, thickness, cv2.LINE_AA)
        elif shape_type == "Square":
            side = min(w, h)
            pt1 = (cx - side // 2, cy - side // 2)
            pt2 = (cx + side // 2, cy + side // 2)
            cv2.rectangle(self.canvas, pt1, pt2, color, thickness, cv2.LINE_AA)
        elif shape_type == "Rectangle":
            pt1 = (x_min, y_min)
            pt2 = (x_max, y_max)
            cv2.rectangle(self.canvas, pt1, pt2, color, thickness, cv2.LINE_AA)
        elif shape_type == "Triangle":
            pts = np.array([
                [cx, y_min],
                [x_min, y_max],
                [x_max, y_max]
            ], np.int32)
            cv2.polylines(self.canvas, [pts], isClosed=True, color=color, thickness=thickness, lineType=cv2.LINE_AA)
        elif shape_type == "Star":
            # Draw 5-point star
            star_pts = []
            for i in range(10):
                angle = i * math.pi / 5 - math.pi / 2
                r = radius if i % 2 == 0 else radius * 0.4
                sx = int(cx + r * math.cos(angle))
                sy = int(cy + r * math.sin(angle))
                star_pts.append([sx, sy])
            pts = np.array(star_pts, np.int32)
            cv2.polylines(self.canvas, [pts], isClosed=True, color=color, thickness=thickness, lineType=cv2.LINE_AA)
        elif shape_type == "Heart":
            # Parametric heart curve
            heart_pts = []
            for t in np.linspace(0, 2 * math.pi, 50):
                hx = int(cx + 16 * (math.sin(t) ** 3) * (radius / 16))
                hy = int(cy - (13 * math.cos(t) - 5 * math.cos(2*t) - 2 * math.cos(3*t) - math.cos(4*t)) * (radius / 16))
                heart_pts.append([hx, hy])
            pts = np.array(heart_pts, np.int32)
            cv2.polylines(self.canvas, [pts], isClosed=True, color=color, thickness=thickness, lineType=cv2.LINE_AA)

        self._save_state_to_history()
        self.last_completed_stroke = []
        self._last_stroke_base_canvas = None

    def draw_text(self, text: str, origin: Tuple[int, int]):
        """Render recognized text onto the canvas."""
        cv2.putText(self.canvas, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 1.2, self.current_color, 3, cv2.LINE_AA)
        self._save_state_to_history()
        self.last_completed_stroke = []
        self._last_stroke_base_canvas = None

    def save_drawing(self, output_dir: Optional[Path] = None) -> str:
        if output_dir is None:
            output_dir = Path(__file__).resolve().parent / "outputs"
        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = output_dir / f"aircanvas_{timestamp}.png"
        cv2.imwrite(str(filename), self.canvas)
        return str(filename)

    def composite(self, frame: np.ndarray) -> np.ndarray:
        """
        Composite the drawing canvas onto the webcam frame.
        Since canvas has white background (255,255,255), pixels where canvas < 255 are drawings.
        This allows clean blending with the webcam background.
        """
        if frame.shape[:2] != self.canvas.shape[:2]:
            resized_canvas = cv2.resize(self.canvas, (frame.shape[1], frame.shape[0]))
        else:
            resized_canvas = self.canvas

        # Create mask of drawings (where canvas is not white)
        gray_canvas = cv2.cvtColor(resized_canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray_canvas, 250, 255, cv2.THRESH_BINARY_INV)

        # Invert mask for background
        mask_inv = cv2.bitwise_not(mask)

        # Extract background from frame and drawing from canvas
        bg = cv2.bitwise_and(frame, frame, mask=mask_inv)
        fg = cv2.bitwise_and(resized_canvas, resized_canvas, mask=mask)

        # Combine
        combined = cv2.add(bg, fg)
        return combined
