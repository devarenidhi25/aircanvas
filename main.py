#!/usr/bin/env python3
"""
main.py - Application entry point and real-time processing loop for AirCanvas.
"""

import cv2
import sys
import time
from pathlib import Path
import numpy as np

from hand_tracker import HandTracker
from gestures import GestureRecognizer
from canvas import CanvasManager, BRUSH_SIZES
from ui import UIManager
from recognition import ShapeRecognizer, HandwritingWorker


def convert_current_mode(app_mode, canvas, shape_recognizer, ocr_recognizer, width, height):
    if app_mode == "Shape":
        shape_input = canvas.shape_recognition_input()
        if shape_input is None:
            print("[INFO] Draw a shape before converting.")
            return
        recognition_canvas, bbox = shape_input

        recognized_shape = shape_recognizer.recognize_shape(recognition_canvas, bbox)
        print(f"[INFO] Recognized shape: {recognized_shape}")
        if recognized_shape != "Unknown":
            canvas.replace_shape_group_with_shape(recognized_shape, bbox)
        else:
            print("[INFO] Shape not recognized. Try drawing a larger, clearer outline.")
    elif app_mode == "Text":
        text_input = canvas.text_recognition_input()
        if text_input is None:
            print("[INFO] Draw a word or line in Text mode before converting.")
            return
        text_canvas, bbox = text_input
        if not ocr_recognizer.submit(text_canvas, bbox):
            print("[INFO] OCR is already recognizing a word. Please wait.")
            return None
        canvas.clear_text_recognition_input()
        print("[INFO] OCR started in background. Press Enter to accept the result, Backspace to discard.")
        return bbox
    return None


def activate_toolbar_button(button, app_mode, canvas, shape_recognizer, ocr_recognizer, width, height):
    """Apply one toolbar action and return the current mode."""
    if button is None:
        return app_mode

    bname = button["name"]
    btype = button["type"]
    if btype == "mode":
        app_mode = bname
        canvas.is_eraser = False
        if app_mode == "Text":
            canvas.clear_text_recognition_input()
            ocr_recognizer.load_async()
        elif app_mode == "Shape":
            canvas.clear_shape_recognition_input()
        print(f"[INFO] Mode switched to: {app_mode}")
    elif btype == "action":
        if bname == "Eraser":
            canvas.toggle_eraser()
            print(f"[INFO] Eraser toggled: {canvas.is_eraser}")
        elif bname == "Undo":
            canvas.undo()
        elif bname == "Redo":
            canvas.redo()
        elif bname == "Clear":
            canvas.clear()
        elif bname == "Save":
            saved_path = canvas.save_drawing()
            print(f"[INFO] Drawing saved to: {saved_path}")
        elif bname == "Convert":
            convert_current_mode(app_mode, canvas, shape_recognizer, ocr_recognizer, width, height)
    elif btype == "color":
        canvas.set_color(bname)
        print(f"[INFO] Color selected: {bname}")
    elif btype == "size":
        canvas.set_brush_size(bname)
        print(f"[INFO] Brush size: {bname}")
    return app_mode


def main():
    print("=== Starting AirCanvas ===")
    width, height = 1280, 720

    # Initialize modules
    tracker = HandTracker()
    gestures = GestureRecognizer()
    canvas = CanvasManager(width=width, height=height)
    ui = UIManager(width=width, height=height)
    shape_recognizer = ShapeRecognizer()
    ocr_recognizer = HandwritingWorker()

    # Open webcam
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    if not cap.isOpened():
        print("[ERROR] Could not open default webcam (camera 0). Please check camera permissions and connection.")
        sys.exit(1)

    print("[INFO] Webcam initialized successfully.")
    print("[INFO] Controls:")
    print("  - Face palm toward camera; gently touch thumb and index, move hand to draw")
    print("  - Separate thumb and index to lift the pen; pinch again to continue")
    print("  - Draw Shape sides or Text letters with multiple pinches, then Convert once")
    print("  - Click toolbar buttons with a mouse or one pinch-and-release")
    print("  - Keyboard shortcuts: Q/Esc (Quit), P (Pen), G (Shape), T (Text), E (Eraser)")
    print("    C (Clear), Z (Undo), Y (Redo), S (Save), Enter (Convert), L (Toggle Landmarks)")
    print("[INFO] Text conversion is optional; press Enter in Text mode after OCR setup.")

    app_mode = "Pen"  # Pen, Shape, Text
    show_landmarks = True
    missed_tracking_frames = 0
    tracking_grace_frames = 6  # bridge a brief detector dropout (about 200 ms)
    max_bridge_distance = 120
    ocr_preview = None
    ocr_preview_bbox = None
    fps_time = time.time()
    fps_counter = 0
    current_fps = 0.0

    cv2.namedWindow("AirCanvas", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("AirCanvas", ui.handle_mouse_event)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Failed to grab frame from webcam.")
            break

        # Mirror frame for natural interaction
        frame = cv2.flip(frame, 1)

        # Fit the camera image without stretching, then run hand detection at
        # half resolution. The same fit geometry is used for canvas coordinates.
        source_h, source_w = frame.shape[:2]
        scale = min(width / source_w, height / source_h)
        fitted_w, fitted_h = max(1, int(source_w * scale)), max(1, int(source_h * scale))
        fitted = cv2.resize(frame, (fitted_w, fitted_h), interpolation=cv2.INTER_LINEAR)
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        offset_x, offset_y = (width - fitted_w) // 2, (height - fitted_h) // 2
        frame[offset_y:offset_y + fitted_h, offset_x:offset_x + fitted_w] = fitted

        # 1. Hand Tracking
        detection_frame = cv2.resize(frame, (width // 2, height // 2), interpolation=cv2.INTER_AREA)
        hands_data = tracker.process_frame(detection_frame)
        if hands_data:
            for hand in hands_data:
                hand["landmarks"] = [(x * 2, y * 2, z * 2) for x, y, z in hand["landmarks"]]
        tracking_active = hands_data is not None and len(hands_data) > 0

        # 2. Gesture Analysis
        gesture_state = gestures.analyze_gestures(hands_data)
        cursor = gesture_state["cursor"]
        pinching = gesture_state["pinching"]
        pinch_started = gesture_state["pinch_started"]

        # A stroke is active only while a pinched hand is in the drawing area.
        # A pinch alone controls the pen. Open-palm classification is not used
        # here because it can overlap a valid pinch and silently suppress ink.
        drawing_gesture = bool(
            cursor and pinching and cursor[1] > ui.toolbar_height
        )
        if drawing_gesture:
            missed_tracking_frames = 0
        elif canvas.current_stroke and not tracking_active:
            missed_tracking_frames += 1
            if missed_tracking_frames > tracking_grace_frames:
                canvas.end_stroke()
                missed_tracking_frames = 0
        elif canvas.current_stroke:
            canvas.end_stroke()
            missed_tracking_frames = 0

        # Toolbar actions are one-shot for each pinch. Mouse clicks use the same path.
        mouse_button = ui.consume_mouse_click()
        if mouse_button:
            if canvas.current_stroke:
                canvas.end_stroke()
            app_mode = activate_toolbar_button(
                mouse_button, app_mode, canvas, shape_recognizer, ocr_recognizer, width, height
            )
            if app_mode == "Text":
                ocr_recognizer.load_async()
        if pinch_started and cursor and cursor[1] <= ui.toolbar_height:
            pinch_button = ui.check_button_click(cursor)
            app_mode = activate_toolbar_button(
                pinch_button, app_mode, canvas, shape_recognizer, ocr_recognizer, width, height
            )
            if app_mode == "Text":
                ocr_recognizer.load_async()
        if drawing_gesture:
            if not canvas.current_stroke:
                canvas.start_stroke(
                    cursor,
                    text_mode=(app_mode == "Text"),
                    shape_mode=(app_mode == "Shape"),
                )
            else:
                previous = canvas.current_stroke[-1]
                distance = ((cursor[0] - previous[0]) ** 2 + (cursor[1] - previous[1]) ** 2) ** 0.5
                if distance > max_bridge_distance:
                    canvas.end_stroke()
                    canvas.start_stroke(
                        cursor,
                        text_mode=(app_mode == "Text"),
                        shape_mode=(app_mode == "Shape"),
                    )
                else:
                    canvas.continue_stroke(cursor)

        # Pick up completed OCR results without blocking the camera loop.
        ocr_result = ocr_recognizer.poll()
        if ocr_result:
            result_bbox, result_text = ocr_result
            if result_text.startswith("[OCR Unavailable"):
                print("[INFO] Install OCR support with: python -m pip install -r requirements-ocr.txt")
                print("[INFO] Then download the model once with: python setup_models.py --ocr")
            elif result_text.startswith("[Recognition Error"):
                print(f"[WARNING] {result_text}")
            elif result_text:
                ocr_preview, ocr_preview_bbox = result_text, result_bbox
                print(f"[INFO] OCR suggestion: {result_text!r}. Press Enter to accept or Backspace to discard.")

        # 4. Canvas Compositing
        display_frame = canvas.composite(frame)

        # 5. Optional Landmark Visualization
        if show_landmarks and tracking_active:
            display_frame = tracker.draw_landmarks(display_frame, hands_data)

        # 6. Render UI Overlays
        app_state = {
            "mode": app_mode,
            "color": canvas.current_color_name,
            "brush_size": canvas.current_brush_size_name,
            "is_eraser": canvas.is_eraser,
            "tracking": tracking_active,
            "pinching": pinching,
            "drawing": drawing_gesture,
            "cursor": cursor,
            "ocr_status": ocr_recognizer.status,
            "ocr_preview": ocr_preview,
            "ocr_preview_bbox": ocr_preview_bbox
        }
        display_frame = ui.draw_ui(display_frame, app_state)

        # Calculate FPS
        fps_counter += 1
        if time.time() - fps_time >= 1.0:
            current_fps = fps_counter / (time.time() - fps_time)
            fps_counter = 0
            fps_time = time.time()

        cv2.putText(display_frame, f"FPS: {current_fps:.1f}", (width - 120, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)

        # Display window
        cv2.imshow("AirCanvas", display_frame)

        # 7. Keyboard Shortcuts
        key = cv2.waitKey(1) & 0xFF
        if key in [27, ord('q'), ord('Q')]:
            break
        elif key in [ord('p'), ord('P')]:
            app_mode = "Pen"
            canvas.is_eraser = False
        elif key in [ord('g'), ord('G')]:
            app_mode = "Shape"
            canvas.is_eraser = False
            canvas.clear_shape_recognition_input()
        elif key in [ord('t'), ord('T')]:
            app_mode = "Text"
            canvas.is_eraser = False
            canvas.clear_text_recognition_input()
            ocr_recognizer.load_async()
        elif key in [ord('e'), ord('E')]:
            canvas.toggle_eraser()
        elif key in [ord('c'), ord('C')]:
            canvas.clear()
        elif key in [ord('z'), ord('Z')]:
            canvas.undo()
        elif key in [ord('y'), ord('Y')]:
            canvas.redo()
        elif key in [ord('s'), ord('S')]:
            path = canvas.save_drawing()
            print(f"[INFO] Saved drawing to {path}")
        elif key in [ord('l'), ord('L')]:
            show_landmarks = not show_landmarks
        elif key == ord('+'):
            sizes = list(BRUSH_SIZES.keys())
            idx = sizes.index(canvas.current_brush_size_name)
            if idx < len(sizes) - 1:
                canvas.set_brush_size(sizes[idx + 1])
        elif key == ord('-'):
            sizes = list(BRUSH_SIZES.keys())
            idx = sizes.index(canvas.current_brush_size_name)
            if idx > 0:
                canvas.set_brush_size(sizes[idx - 1])
        elif key == 13:  # Enter key
            if canvas.current_stroke:
                canvas.end_stroke()
            if app_mode == "Text" and ocr_preview:
                x1, y1, _, y2 = ocr_preview_bbox
                baseline = min(height - 10, max(35, y2 + 35))
                canvas.draw_text(ocr_preview, (max(10, x1), baseline))
                print(f"[INFO] Accepted OCR text: {ocr_preview}")
                ocr_preview = ocr_preview_bbox = None
            else:
                submitted_bbox = convert_current_mode(
                    app_mode, canvas, shape_recognizer, ocr_recognizer, width, height
                )
                if submitted_bbox:
                    ocr_preview_bbox = submitted_bbox
        elif key in (8, 127):  # Backspace discards a suggestion
            if ocr_preview:
                print(f"[INFO] Discarded OCR suggestion: {ocr_preview}")
                ocr_preview = ocr_preview_bbox = None

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    tracker.close()
    print("[INFO] AirCanvas exited gracefully.")

if __name__ == "__main__":
    main()
