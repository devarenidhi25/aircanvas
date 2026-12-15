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

from recognition import ShapeRecognizer, HandwritingWorker
import threading
import time

class TestShapeRecognizer(unittest.TestCase):
    def setUp(self):
        # Create a blank white canvas 400x400
        self.canvas = np.ones((400, 400, 3), dtype=np.uint8) * 255

    @staticmethod
    def sample_closed_path(vertices, samples_per_edge=10):
        points = []
        for start, end in zip(vertices, vertices[1:] + vertices[:1]):
            segment = np.linspace(start, end, samples_per_edge, endpoint=False)
            points.extend(map(tuple, segment.astype(int)))
        points.append(points[0])
        return points

    def test_recognize_circle(self):
        # Draw a black circle in the center
        cv2.circle(self.canvas, (200, 200), 60, (0, 0, 0), 3)
        bbox = (130, 130, 270, 270)
        shape = ShapeRecognizer.recognize_shape(self.canvas, bbox)
        self.assertEqual(shape, "Circle")

    def test_rough_raster_circle_is_not_misclassified_as_square(self):
        # A slightly uneven, hand-like outline often has a four-corner hull.
        points = []
        for angle in np.linspace(0, 2 * np.pi, 100, endpoint=False):
            radius = 62 + 3 * np.sin(5 * angle)
            points.append((int(200 + radius * np.cos(angle)), int(200 + radius * np.sin(angle))))
        cv2.polylines(self.canvas, [np.asarray(points, np.int32)], True, (0, 0, 0), 8, cv2.LINE_AA)
        shape = ShapeRecognizer.recognize_shape(self.canvas, (120, 120, 280, 280))
        self.assertEqual(shape, "Circle")

    def test_recognize_square(self):
        # Draw a black square in the center
        cv2.rectangle(self.canvas, (150, 150), (250, 250), (0, 0, 0), 3)
        bbox = (140, 140, 260, 260)
        shape = ShapeRecognizer.recognize_shape(self.canvas, bbox)
        self.assertIn(shape, ["Square", "Rectangle"])

    def test_recognize_triangle_with_small_closure_gap_and_trace_bump(self):
        points = []
        vertices = [(100, 40), (40, 150), (165, 150), (104, 43)]
        for start, end in zip(vertices, vertices[1:]):
            segment = np.linspace(start, end, 18, endpoint=False)
            points.extend(map(tuple, segment.astype(int)))
        # A small overshoot at the apex should not change the hull class.
        points.extend([(108, 36), (106, 40), (104, 43)])

        shape = ShapeRecognizer.recognize_shape(self.canvas, (20, 20, 190, 170), points)
        self.assertEqual(shape, "Triangle")

    def test_unclosed_open_v_is_not_forced_into_a_shape(self):
        points = []
        for start, end in [((50, 150), (100, 40)), ((100, 40), (160, 150))]:
            segment = np.linspace(start, end, 20, endpoint=True)
            points.extend(map(tuple, segment.astype(int)))

        shape = ShapeRecognizer.recognize_shape(self.canvas, (30, 20, 180, 170), points)
        self.assertEqual(shape, "Unknown")

    def test_recognize_square_from_hand_path(self):
        points = self.sample_closed_path([(50, 50), (150, 50), (150, 150), (50, 150)])
        shape = ShapeRecognizer.recognize_shape(self.canvas, (40, 40, 160, 160), points)
        self.assertEqual(shape, "Square")

    def test_recognize_circle_from_hand_path(self):
        points = [
            (int(100 + 60 * np.cos(angle)), int(100 + 60 * np.sin(angle)))
            for angle in np.linspace(0, 2 * np.pi, 80, endpoint=False)
        ]
        points.append(points[0])
        shape = ShapeRecognizer.recognize_shape(self.canvas, (30, 30, 170, 170), points)
        self.assertEqual(shape, "Circle")

    def test_recognize_star_from_hand_path(self):
        vertices = []
        for index in range(10):
            angle = index * np.pi / 5 - np.pi / 2
            radius = 70 if index % 2 == 0 else 30
            vertices.append((int(100 + radius * np.cos(angle)), int(100 + radius * np.sin(angle))))
        points = self.sample_closed_path(vertices, samples_per_edge=6)
        shape = ShapeRecognizer.recognize_shape(self.canvas, (20, 20, 180, 180), points)
        self.assertEqual(shape, "Star")


class TestHandwritingWorker(unittest.TestCase):
    def test_recognition_is_dispatched_off_caller_thread(self):
        release = threading.Event()

        class FakeRecognizer:
            def load_model(self):
                return True

            def recognize(self, image, bbox):
                release.wait(1.0)
                return "hello"

        worker = HandwritingWorker(FakeRecognizer())
        image = np.zeros((20, 20, 3), np.uint8)
        started = time.perf_counter()
        self.assertTrue(worker.submit(image, (0, 0, 19, 19)))
        self.assertLess(time.perf_counter() - started, 0.1)
        self.assertIsNone(worker.poll())
        release.set()
        deadline = time.time() + 1.0
        result = None
        while result is None and time.time() < deadline:
            result = worker.poll()
            time.sleep(0.01)
        self.assertEqual(result, ((0, 0, 19, 19), "hello"))

if __name__ == "__main__":
    unittest.main()
