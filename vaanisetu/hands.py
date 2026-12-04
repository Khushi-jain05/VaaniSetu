"""Hand detection with MediaPipe HandLandmarker (Tasks API) and OpenCV helpers.

Convention used everywhere in the project: detection always runs on the
un-mirrored camera frame (the same view as an ordinary photo), which is what the
MediaPipe Tasks HandLandmarker's handedness labels assume. Webcam frames are
flipped into a mirror view only *after* detection, for display.
"""
from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from . import config

# Pairs of landmark indices that form the hand skeleton (for drawing only).
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # little + palm
]


def ensure_hand_model() -> str:
    """Download the MediaPipe hand landmarker model on first use."""
    path = config.HAND_MODEL_PATH
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading MediaPipe hand model to {path} ...")
        urllib.request.urlretrieve(config.HAND_MODEL_URL, path)
    return str(path)


@dataclass
class HandResult:
    landmarks: np.ndarray   # shape (21, 3): normalised x, y in [0, 1] and relative z
    handedness: str         # "Left" or "Right"
    score: float            # handedness confidence
    aspect: float           # frame width / height

    def to_row(self) -> dict:
        """Flatten into the CSV/model-input format: x1, y1, z1 ... z21, is_left, aspect."""
        row = {col: float(v) for col, v in zip(config.LANDMARK_COLS, self.landmarks.reshape(-1))}
        row["is_left"] = 1 if self.handedness == "Left" else 0
        row["aspect"] = self.aspect
        return row


class HandDetector:
    """Thin wrapper around HandLandmarker for single-hand detection.

    mode="video" for webcam streams (uses tracking between frames),
    mode="image" for independent still images.
    """

    def __init__(self, mode: str = "video", min_detection_confidence: float = 0.6,
                 min_tracking_confidence: float = 0.5):
        running_mode = {
            "video": vision.RunningMode.VIDEO,
            "image": vision.RunningMode.IMAGE,
        }[mode]
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=ensure_hand_model()),
            running_mode=running_mode,
            num_hands=1,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.mode = mode
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._t0 = time.monotonic()
        self._last_ts = -1

    def detect(self, frame_bgr: np.ndarray) -> HandResult | None:
        """Return landmarks for the most confident hand in a BGR frame, or None."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

        if self.mode == "video":
            ts = int((time.monotonic() - self._t0) * 1000)
            ts = max(ts, self._last_ts + 1)   # timestamps must strictly increase
            self._last_ts = ts
            result = self._landmarker.detect_for_video(image, ts)
        else:
            result = self._landmarker.detect(image)

        if not result.hand_landmarks:
            return None
        lms = result.hand_landmarks[0]
        hand = result.handedness[0][0]
        coords = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
        return HandResult(coords, hand.category_name, float(hand.score), w / h)

    def close(self):
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def draw_hand(frame_bgr: np.ndarray, hand: HandResult, color=(0, 200, 255)) -> None:
    """Draw the 21 landmarks and skeleton onto the frame in place."""
    h, w = frame_bgr.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y, _ in hand.landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame_bgr, pts[a], pts[b], (255, 255, 255), 2)
    for i, p in enumerate(pts):
        cv2.circle(frame_bgr, p, 5 if i in (4, 8, 12, 16, 20) else 3, color, -1)


def put_text(frame, text, org, scale=0.7, color=(255, 255, 255), thickness=2, bg=(0, 0, 0)):
    """Readable text with a dark outline."""
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, bg, thickness + 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
