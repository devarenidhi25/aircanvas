#!/usr/bin/env python3
"""
test_recognition.py - Automated unit tests for geometric shape recognition in AirCanvas.
"""

import unittest
import numpy as np
import cv2
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from recognition import ShapeRecognizer

class TestShapeRecognizer(unittest.TestCase):
    def setUp(self):
        # Create a blank white canvas 400x400
        self.canvas = np.ones((400, 400, 3), dtype=np.uint8) * 255

    def test_recognize_circle(self):
        # Draw a black circle in the center
        cv2.circle(self.canvas, (200, 200), 60, (0, 0, 0), 3)
        bbox = (130, 130, 270, 270)
        shape = ShapeRecognizer.recognize_shape(self.canvas, bbox)
        self.assertEqual(shape, "Circle")

    def test_recognize_square(self):
        # Draw a black square in the center
        cv2.rectangle(self.canvas, (150, 150), (250, 250), (0, 0, 0), 3)
        bbox = (140, 140, 260, 260)
        shape = ShapeRecognizer.recognize_shape(self.canvas, bbox)
        self.assertIn(shape, ["Square", "Rectangle"])

if __name__ == "__main__":
    unittest.main()
