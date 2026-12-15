#!/usr/bin/env python3
"""
hand_tracker.py - MediaPipe Hand Landmarker integration for AirCanvas.
Detects hands, extracts 21 landmarks, converts to pixel coordinates, and handles tracking state.
"""

import os
import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any

try:
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    MP_AVAILABLE = True
except ImportError:
    MP_AVAILABLE = False

class HandTracker:
    def __init__(self, model_path: Optional[str] = None, num_hands: int = 1, min_detection_confidence: float = 0.45, min_tracking_confidence: float = 0.45):
        self.mp_available = MP_AVAILABLE
        self.detector = None
        self.latest_results = None
        self.timestamp_ms = 0

        if not self.mp_available:
            print("[WARNING] MediaPipe not installed. HandTracker will run in mock/fallback mode.")
            return

        if model_path is None:
            # Default path in project models/
            project_root = Path(__file__).resolve().parent
            model_path = str(project_root / "models" / "hand_landmarker.task")

        self.model_path = model_path
        self._initialize_detector(num_hands, min_detection_confidence, min_tracking_confidence)

    def _initialize_detector(self, num_hands: int, min_detection_confidence: float, min_tracking_confidence: float):
        if not os.path.exists(self.model_path):
            print(f"[WARNING] Hand landmarker model not found at {self.model_path}. Run setup_models.py first.")
            return

        try:
            base_options = python.BaseOptions(model_asset_path=self.model_path)
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_hands=num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence
            )
            self.detector = vision.HandLandmarker.create_from_options(options)
            print(f"[INFO] MediaPipe HandLandmarker initialized successfully from {self.model_path}")
        except Exception as e:
            print(f"[ERROR] Failed to initialize MediaPipe HandLandmarker: {e}")
            self.detector = None

    def process_frame(self, frame: np.ndarray) -> Optional[List[Dict[str, Any]]]:
        """
        Process an OpenCV BGR frame and return list of detected hands with landmark pixel coordinates.
        Each hand dict contains:
            'landmarks': list of (x, y, z) pixel coordinates for 21 landmarks
            'normalized_landmarks': list of (x, y, z) normalized coordinates (0.0 to 1.0)
            'handedness': 'Left' or 'Right'
        """
        if self.detector is None or not self.mp_available:
            return None

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        self.timestamp_ms += 33
        try:
            self.latest_results = self.detector.detect_for_video(mp_image, self.timestamp_ms)
        except Exception as e:
            # Fallback or ignore frame error
            return None

        if not self.latest_results or not self.latest_results.hand_landmarks:
            return None

        h, w, _ = frame.shape
        hands_data = []

        for idx, hand_landmarks in enumerate(self.latest_results.hand_landmarks):
            pixel_landmarks = []
            norm_landmarks = []
            for lm in hand_landmarks:
                px = int(lm.x * w)
                py = int(lm.y * h)
                pz = lm.z
                pixel_landmarks.append((px, py, pz))
                norm_landmarks.append((lm.x, lm.y, lm.z))

            handedness_str = "Right"
            if self.latest_results.handedness and idx < len(self.latest_results.handedness):
                handedness_str = self.latest_results.handedness[idx][0].category_name

            hands_data.append({
                'landmarks': pixel_landmarks,
                'normalized_landmarks': norm_landmarks,
                'handedness': handedness_str
            })

        return hands_data

    def draw_landmarks(self, frame: np.ndarray, hands_data: List[Dict[str, Any]]) -> np.ndarray:
        """
        Optionally draw hand landmarks and connections on the frame using OpenCV.
        """
        if not hands_data:
            return frame

        # MediaPipe hand connections definition
        CONNECTIONS = [
            (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
            (0, 5), (5, 6), (6, 7), (7, 8),        # Index
            (5, 9), (9, 10), (10, 11), (11, 12),  # Middle
            (9, 13), (13, 14), (14, 15), (15, 16),# Ring
            (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
            (0, 17)                               # Palm
        ]

        annotated = frame.copy()
        for hand in hands_data:
            lms = hand['landmarks']
            # Draw connections
            for conn in CONNECTIONS:
                pt1 = lms[conn[0]][:2]
                pt2 = lms[conn[1]][:2]
                cv2.line(annotated, pt1, pt2, (0, 255, 128), 2)
            # Draw landmark points
            for lm in lms:
                cv2.circle(annotated, (lm[0], lm[1]), 4, (0, 0, 255), -1)

        return annotated

    def close(self):
        if self.detector:
            self.detector.close()
            self.detector = None
