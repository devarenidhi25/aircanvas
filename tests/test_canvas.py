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

if __name__ == "__main__":
    unittest.main()
