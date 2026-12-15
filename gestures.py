#!/usr/bin/env python3
"""
gestures.py - Rule-based gesture recognition, cursor smoothing, and debouncing for AirCanvas.
"""

import numpy as np
from typing import List, Tuple, Dict, Any, Optional

class GestureRecognizer:
    def __init__(self, smoothing_alpha: float = 0.45):
        self.alpha = smoothing_alpha
        self.smoothed_cursor: Optional[Tuple[int, int]] = None

        # Pinch state management with hysteresis
        self.is_pinching = False
        self.pinch_activate_thresh = 0.12  # Fraction of hand scale
        self.pinch_release_thresh = 0.18   # Fraction of hand scale
        self._release_frames = 0
        self._release_debounce = 2
        self._tracking_miss_frames = 0
        self._tracking_grace_frames = 6

        # Gesture hold timers for mode switches
        self.two_fingers_start_time = 0.0
        self.two_fingers_hold_duration = 0.6  # seconds to hold for shape mode switch

    def smooth_cursor(self, current_pt: Tuple[int, int]) -> Tuple[int, int]:
        if self.smoothed_cursor is None:
            self.smoothed_cursor = current_pt
        else:
            sx = int(self.alpha * current_pt[0] + (1 - self.alpha) * self.smoothed_cursor[0])
            sy = int(self.alpha * current_pt[1] + (1 - self.alpha) * self.smoothed_cursor[1])
            self.smoothed_cursor = (sx, sy)
        return self.smoothed_cursor

    def calculate_hand_scale(self, landmarks: List[Tuple[float, float, float]]) -> float:
        """Calculate hand scale based on distance between wrist (0) and middle finger MCP (9)."""
        if not landmarks or len(landmarks) < 10:
            return 1.0
        wrist = np.array(landmarks[0][:2])
        middle_mcp = np.array(landmarks[9][:2])
        scale = np.linalg.norm(wrist - middle_mcp)
        return max(scale, 1.0)  # Avoid zero division

    def detect_pinch(self, landmarks: List[Tuple[float, float, float]]) -> bool:
        """Detect thumb-index pinch using normalized distance relative to hand scale."""
        if not landmarks or len(landmarks) < 9:
            return False

        thumb_tip = np.array(landmarks[4][:2])
        index_tip = np.array(landmarks[8][:2])
        pinch_dist = np.linalg.norm(thumb_tip - index_tip)

        hand_scale = self.calculate_hand_scale(landmarks)
        norm_dist = pinch_dist / hand_scale

        if not self.is_pinching:
            if norm_dist < self.pinch_activate_thresh:
                self.is_pinching = True
                self._release_frames = 0
        else:
            if norm_dist > self.pinch_release_thresh:
                self._release_frames += 1
                if self._release_frames >= self._release_debounce:
                    self.is_pinching = False
                    self._release_frames = 0
            else:
                self._release_frames = 0

        return self.is_pinching

    def is_two_fingers_raised(self, landmarks: List[Tuple[float, float, float]]) -> bool:
        """Detect if index and middle fingers are raised while ring and pinky are folded."""
        if not landmarks or len(landmarks) < 21:
            return False

        # Tips: Index(8), Middle(12), Ring(16), Pinky(20)
        # PIPs: Index(6), Middle(10), Ring(14), Pinky(18)
        index_up = landmarks[8][1] < landmarks[6][1]
        middle_up = landmarks[12][1] < landmarks[10][1]
        ring_down = landmarks[16][1] > landmarks[14][1]
        pinky_down = landmarks[20][1] > landmarks[18][1]

        return index_up and middle_up and ring_down and pinky_down

    def is_open_palm(self, landmarks: List[Tuple[float, float, float]]) -> bool:
        """Detect if all 5 fingers are extended (open palm)."""
        if not landmarks or len(landmarks) < 21:
            return False

        # Check if tips are above PIP joints for all 4 fingers
        fingers_up = (
            landmarks[8][1] < landmarks[6][1] and
            landmarks[12][1] < landmarks[10][1] and
            landmarks[16][1] < landmarks[14][1] and
            landmarks[20][1] < landmarks[18][1]
        )
        return fingers_up

    def analyze_gestures(self, hands_data: Optional[List[Dict[str, Any]]]) -> Dict[str, Any]:
        """
        Analyze hand tracking data and return current gesture state:
        - cursor: smoothed index fingertip or thumb-index midpoint while pinching
        - pinching: boolean
        - pinch_started: one-frame rising edge for a new pinch
        - two_fingers: boolean
        - open_palm: boolean
        - handedness: string
        """
        result = {
            "cursor": None,
            "pinching": False,
            "pinch_started": False,
            "two_fingers": False,
            "open_palm": False,
            "handedness": "Right"
        }

        if not hands_data or len(hands_data) == 0:
            self._tracking_miss_frames += 1
            if self._tracking_miss_frames > self._tracking_grace_frames:
                self.smoothed_cursor = None
                self.is_pinching = False
                self._release_frames = 0
            result["pinching"] = self.is_pinching
            return result

        self._tracking_miss_frames = 0
        hand = hands_data[0]
        lms = hand['landmarks']
        result["handedness"] = hand['handedness']

        was_pinching = self.is_pinching
        result["pinching"] = self.detect_pinch(lms)
        result["pinch_started"] = result["pinching"] and not was_pinching
        # The midpoint gives a stable, orientation-independent target while
        # pinching. Use the index tip for normal cursor movement and toolbar aim.
        if result["pinching"]:
            thumb_tip = lms[4]
            index_tip = lms[8]
            cursor_pt = (
                int((thumb_tip[0] + index_tip[0]) / 2),
                int((thumb_tip[1] + index_tip[1]) / 2),
            )
        else:
            cursor_pt = (lms[8][0], lms[8][1])
        result["cursor"] = self.smooth_cursor(cursor_pt)

        result["two_fingers"] = self.is_two_fingers_raised(lms)
        result["open_palm"] = self.is_open_palm(lms)

        return result
