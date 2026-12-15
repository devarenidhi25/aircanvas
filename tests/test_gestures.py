#!/usr/bin/env python3
"""
test_gestures.py - Automated unit tests for gesture recognition and cursor smoothing in AirCanvas.
"""

import unittest
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gestures import GestureRecognizer

class TestGestureRecognizer(unittest.TestCase):
    def setUp(self):
        self.recognizer = GestureRecognizer(smoothing_alpha=0.5)

    def test_cursor_smoothing(self):
        pt1 = (100, 100)
        smoothed1 = self.recognizer.smooth_cursor(pt1)
        self.assertEqual(smoothed1, (100, 100))

        pt2 = (200, 200)
        smoothed2 = self.recognizer.smooth_cursor(pt2)
        # alpha=0.5 -> expected (150, 150)
        self.assertEqual(smoothed2, (150, 150))

    def test_hand_scale_calculation(self):
        # Mock 21 landmarks where wrist is at (0,0) and middle MCP (9) is at (0, 100)
        landmarks = [(0, 0, 0)] * 21
        landmarks[0] = (0, 0, 0)
        landmarks[9] = (0, 100, 0)
        scale = self.recognizer.calculate_hand_scale(landmarks)
        self.assertEqual(scale, 100.0)

    def test_pinch_detection(self):
        # Mock landmarks where thumb tip (4) and index tip (8) are close
        landmarks = [(0, 0, 0)] * 21
        landmarks[0] = (0, 0, 0)
        landmarks[9] = (0, 100, 0)  # scale = 100
        landmarks[4] = (50, 50, 0)
        landmarks[8] = (52, 52, 0)  # distance ~ 2.8 -> norm_dist ~ 0.028 (< 0.12 activate)

        pinching = self.recognizer.detect_pinch(landmarks)
        self.assertTrue(pinching)

    def test_pinching_produces_one_start_edge_until_released(self):
        landmarks = [(0, 0, 0)] * 21
        landmarks[0] = (0, 0, 0)
        landmarks[9] = (0, 100, 0)
        landmarks[4] = (50, 50, 0)
        landmarks[8] = (52, 52, 0)
        hand = {"landmarks": landmarks, "handedness": "Right"}

        self.assertTrue(self.recognizer.analyze_gestures([hand])["pinch_started"])
        self.assertFalse(self.recognizer.analyze_gestures([hand])["pinch_started"])

        landmarks[8] = (100, 100, 0)
        self.assertTrue(self.recognizer.analyze_gestures([hand])["pinching"])
        self.assertFalse(self.recognizer.analyze_gestures([hand])["pinching"])
        landmarks[8] = (52, 52, 0)
        self.assertTrue(self.recognizer.analyze_gestures([hand])["pinch_started"])

    def test_brief_hand_tracking_dropout_keeps_pinch_state(self):
        landmarks = [(0, 0, 0)] * 21
        landmarks[0] = (0, 0, 0)
        landmarks[9] = (0, 100, 0)
        landmarks[4] = (50, 50, 0)
        landmarks[8] = (52, 52, 0)
        hand = {"landmarks": landmarks, "handedness": "Right"}

        self.assertTrue(self.recognizer.analyze_gestures([hand])["pinching"])
        self.assertTrue(self.recognizer.analyze_gestures(None)["pinching"])
        self.assertTrue(self.recognizer.analyze_gestures([hand])["pinching"])

if __name__ == "__main__":
    unittest.main()
