#!/usr/bin/env python3
"""
ui.py - Virtual toolbar rendering, button hitboxes, status overlays, and UI feedback for AirCanvas.
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple, Any, Optional

class UIManager:
    def __init__(self, width: int = 1280, height: int = 720):
        self.width = width
        self.height = height

        # Define toolbar layout
        self.toolbar_height = 90
        self.buttons = []
        self._mouse_click_point: Optional[Tuple[int, int]] = None
        self._init_buttons()

    def _init_buttons(self):
        """Define buttons across the top toolbar."""
        # Categories / Actions
        tools = [
            ("Pen", "mode"),
            ("Shape", "mode"),
            ("Text", "mode"),
            ("Eraser", "action"),
            ("Undo", "action"),
            ("Redo", "action"),
            ("Clear", "action"),
            ("Save", "action"),
            ("Convert", "action"),
            ("Thin", "size"),
            ("Medium", "size"),
            ("Thick", "size")
        ]

        colors = ["Purple", "Blue", "Green", "Yellow", "Red", "White", "Black"]

        start_x = 20
        y = 15
        btn_h = 35

        # Tool & Action buttons
        for name, category in tools:
            w = max(60, len(name) * 11 + 16)
            self.buttons.append({
                "name": name,
                "type": category,
                "box": (start_x, y, w, btn_h)
            })
            start_x += w + 10

        # Color palette buttons on second row of toolbar
        color_start_x = 20
        color_y = 55
        color_w = 45
        color_h = 25

        for c_name in colors:
            self.buttons.append({
                "name": c_name,
                "type": "color",
                "box": (color_start_x, color_y, color_w, color_h)
            })
            color_start_x += color_w + 8

    def check_button_click(self, pt: Tuple[int, int]) -> Optional[Dict[str, str]]:
        """Check if cursor point (x, y) hits any toolbar button."""
        x, y = pt
        if y > self.toolbar_height:
            return None

        for btn in self.buttons:
            bx, by, bw, bh = btn["box"]
            if bx <= x <= bx + bw and by <= y <= by + bh:
                return btn
        return None

    def handle_mouse_event(self, event: int, x: int, y: int, flags: int = 0, param: Any = None):
        """Record a single left-button press for the main loop to process."""
        if event == cv2.EVENT_LBUTTONDOWN:
            self._mouse_click_point = (x, y)

    def consume_mouse_click(self) -> Optional[Dict[str, str]]:
        """Return and clear the toolbar button selected by the latest mouse press."""
        point = self._mouse_click_point
        self._mouse_click_point = None
        return self.check_button_click(point) if point is not None else None

    def draw_ui(self, frame: np.ndarray, app_state: Dict[str, Any]) -> np.ndarray:
        """
        Render virtual toolbar, status overlay, cursor indicator, and instructions on frame.
        """
        overlay = frame.copy()

        # 1. Semi-transparent dark toolbar background
        cv2.rectangle(overlay, (0, 0), (self.width, self.toolbar_height), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        # Draw divider line under toolbar
        cv2.line(frame, (0, self.toolbar_height), (self.width, self.toolbar_height), (80, 80, 80), 2)

        # 2. Render buttons
        current_mode = app_state.get("mode", "Pen")
        current_color = app_state.get("color", "Purple")
        current_size = app_state.get("brush_size", "Medium")
        is_eraser = app_state.get("is_eraser", False)

        for btn in self.buttons:
            bx, by, bw, bh = btn["box"]
            bname = btn["name"]
            btype = btn["type"]

            # Determine button highlight/state
            is_active = False
            if btype == "mode" and bname == current_mode and not is_eraser:
                is_active = True
            elif btype == "action" and bname == "Eraser" and is_eraser:
                is_active = True
            elif btype == "color" and bname == current_color:
                is_active = True
            elif btype == "size" and bname == current_size:
                is_active = True

            # Button background color
            if is_active:
                bg_color = (0, 180, 100)  # Active green/teal
            else:
                bg_color = (70, 70, 70)   # Default dark gray

            # If color button, use actual swatch color
            if btype == "color":
                from canvas import COLORS
                bg_color = COLORS.get(bname, (100, 100, 100))

            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), bg_color, -1)
            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (200, 200, 200), 1)

            # Button text
            text_color = (255, 255, 255)
            if btype == "color":
                # Make text readable on light colors
                text_color = (0, 0, 0) if bname in ["Yellow", "White", "Cyan"] else (255, 255, 255)

            font_scale = 0.5 if btype == "color" else 0.55
            cv2.putText(frame, bname, (bx + 8, by + 22), cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, 1, cv2.LINE_AA)

        # 3. Status bar at bottom
        status_h = 40
        status_y = self.height - status_h
        cv2.rectangle(frame, (0, status_y), (self.width, self.height), (20, 20, 20), -1)

        tracking_status = "Active" if app_state.get("tracking", False) else "Searching..."
        pinching = app_state.get("pinching", False)
        drawing = app_state.get("drawing", pinching)
        if is_eraser and drawing:
            pinching_status = "ERASING"
        else:
            pinching_status = "DRAWING" if drawing else "Ready"

        status_text = f"Mode: {current_mode} | Color: {current_color} | Size: {current_size} | Status: {pinching_status} | Hand: {tracking_status} | Q: Quit"
        cv2.putText(frame, status_text, (15, status_y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)

        ocr_status = app_state.get("ocr_status")
        if current_mode == "Text" and ocr_status in ("Loading OCR model...", "Recognizing..."):
            cv2.putText(frame, ocr_status, (self.width - 300, status_y + 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 1, cv2.LINE_AA)

        preview = app_state.get("ocr_preview")
        preview_bbox = app_state.get("ocr_preview_bbox")
        if preview and preview_bbox:
            x1, y1, x2, y2 = preview_bbox
            top = max(self.toolbar_height + 4, y1 - 40)
            cv2.putText(frame, f"OCR: {preview}  [Enter accept / Backspace discard]",
                        (max(10, x1), top), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (0, 220, 255), 2, cv2.LINE_AA)

        # 4. Draw cursor indicator if present
        cursor = app_state.get("cursor")
        if cursor:
            cx, cy = cursor
            pinching = app_state.get("pinching", False)
            cursor_color = (0, 0, 255) if pinching else (0, 255, 255)
            radius = 10 if pinching else 6
            cv2.circle(frame, (cx, cy), radius, cursor_color, -1)
            cv2.circle(frame, (cx, cy), radius + 3, (255, 255, 255), 2)

        return frame
