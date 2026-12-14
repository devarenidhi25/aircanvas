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
        self.assertEqual(bbox, (90, 90, 170, 140))
        self.assertTrue(np.any(isolated_canvas[90:141, 90:171] < 240))
        self.assertFalse(np.any(isolated_canvas[240:261, 290:351] < 240))
        self.assertFalse(np.any(isolated_canvas[70:101, 190:260] < 240))

        self.canvas.clear_text_recognition_input()
        self.assertIsNone(self.canvas.text_recognition_input())

if __name__ == "__main__":
    unittest.main()
