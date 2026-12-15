#!/usr/bin/env python3
"""
test_canvas.py - Automated unit tests for canvas management, undo/redo, and clearing in AirCanvas.
"""

import unittest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from canvas import CanvasManager

class TestCanvasManager(unittest.TestCase):
    def setUp(self):
        self.canvas = CanvasManager(width=400, height=300)

    def test_initial_canvas(self):
        self.assertEqual(self.canvas.canvas.shape, (300, 400, 3))
        # Initial canvas is white (255, 255, 255)
        self.assertTrue(np.all(self.canvas.canvas == 255))

    def test_stroke_and_undo_redo(self):
        initial_sum = np.sum(self.canvas.canvas)
        self.canvas.start_stroke((50, 50))
        self.canvas.continue_stroke((100, 100))
        self.canvas.end_stroke()

        stroke_sum = np.sum(self.canvas.canvas)
        self.assertNotEqual(initial_sum, stroke_sum)

        # Test Undo
        self.canvas.undo()
        undone_sum = np.sum(self.canvas.canvas)
        self.assertEqual(undone_sum, initial_sum)

        # Test Redo
        self.canvas.redo()
        redone_sum = np.sum(self.canvas.canvas)
        self.assertEqual(redone_sum, stroke_sum)

    def test_clear_canvas(self):
        self.canvas.start_stroke((10, 10))
        self.canvas.continue_stroke((50, 50))
        self.canvas.end_stroke()

        self.canvas.clear()
        self.assertTrue(np.all(self.canvas.canvas == 255))

    def test_text_recognition_input_contains_only_recent_text_mode_strokes(self):
        # A normal Pen stroke must not enter the next OCR crop.
        self.canvas.start_stroke((300, 250))
        self.canvas.continue_stroke((340, 250))
        self.canvas.end_stroke()
        self.canvas.draw_text("OLD", (200, 80))

        self.canvas.start_stroke((100, 100), text_mode=True)
        self.canvas.continue_stroke((150, 100))
        self.canvas.end_stroke()
        self.canvas.start_stroke((150, 100), text_mode=True)
        self.canvas.continue_stroke((160, 130))
        self.canvas.end_stroke()

        recognition_input = self.canvas.text_recognition_input(padding=10)
        self.assertIsNotNone(recognition_input)
        isolated_canvas, bbox = recognition_input
        self.assertEqual(bbox, (82, 82, 178, 148))
        self.assertTrue(np.any(isolated_canvas[82:149, 82:179] < 240))
        self.assertFalse(np.any(isolated_canvas[240:261, 290:351] < 240))
        self.assertFalse(np.any(isolated_canvas[70:101, 190:260] < 240))

        self.canvas.clear_text_recognition_input()
        self.assertIsNone(self.canvas.text_recognition_input())

    def test_undo_removes_only_the_last_text_stroke_from_ocr_input(self):
        self.canvas.start_stroke((70, 100), text_mode=True)
        self.canvas.continue_stroke((120, 100))
        self.canvas.end_stroke()
        self.canvas.start_stroke((140, 100), text_mode=True)
        self.canvas.continue_stroke((180, 100))
        self.canvas.end_stroke()

        self.canvas.undo()
        _, bbox = self.canvas.text_recognition_input(padding=10)
        self.assertEqual(bbox, (52, 82, 138, 118))

    def test_text_eraser_updates_the_pending_ocr_image(self):
        self.canvas.start_stroke((80, 100), text_mode=True)
        self.canvas.continue_stroke((160, 100))
        self.canvas.end_stroke()

        self.canvas.is_eraser = True
        self.canvas.start_stroke((120, 95), text_mode=True)
        self.canvas.continue_stroke((120, 105))
        self.canvas.end_stroke()
        self.canvas.is_eraser = False

        image, _ = self.canvas.text_recognition_input()
        self.assertTrue(np.all(image[96:105, 116:125] == 255))

    def test_shape_group_combines_separate_pinches_and_preserves_earlier_drawing(self):
        self.canvas.start_stroke((20, 30))
        self.canvas.continue_stroke((50, 30))
        self.canvas.end_stroke()

        for start, end in [((100, 60), (50, 150)), ((50, 150), (150, 150)), ((150, 150), (100, 60))]:
            self.canvas.start_stroke(start, shape_mode=True)
            self.canvas.continue_stroke(end)
            self.canvas.end_stroke()

        image, bbox = self.canvas.shape_recognition_input()
        from recognition import ShapeRecognizer
        shape = ShapeRecognizer.recognize_shape(image, bbox)
        self.assertEqual(shape, "Triangle")

        self.canvas.replace_shape_group_with_shape(shape, bbox)
        self.assertTrue(np.any(self.canvas.canvas[25:36, 15:56] < 240))
        self.assertIsNone(self.canvas.shape_recognition_input())

if __name__ == "__main__":
    unittest.main()
