"""Feature engineering for hand landmarks.

The model input is 65 columns: the 63 raw MediaPipe coordinates (x1..z21) plus
`is_left` and `aspect`. LandmarkNormalizer turns them into 63 model features and
lives *inside* the saved sklearn Pipeline, so training and real-time prediction
always use exactly the same feature preparation.

Modes (compared as an experiment during training):
  raw   - the coordinates as MediaPipe returns them. They depend on where the hand
          is in the frame and how far it is from the camera.
  wrist - translation, scale and handedness invariant:
          1. correct x for the frame aspect ratio (x and y are normalised by
             width and height separately),
          2. move the wrist (landmark 1) to the origin,
          3. divide by the wrist-to-middle-finger-base distance (hand size),
          4. mirror left hands so they look like right hands.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from . import config

WRIST, MIDDLE_MCP = 0, 9
FEATURE_MODES = ("raw", "wrist")


def _as_array(X) -> np.ndarray:
    if isinstance(X, pd.DataFrame):
        X = X[config.MODEL_INPUT_COLS].to_numpy()
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    if X.shape[1] != len(config.MODEL_INPUT_COLS):
        raise ValueError(f"Expected {len(config.MODEL_INPUT_COLS)} input columns, got {X.shape[1]}")
    return X


def normalise_landmarks(X, mode: str = "wrist") -> np.ndarray:
    X = _as_array(X)
    coords = X[:, :63].reshape(-1, 21, 3).copy()
    if mode == "raw":
        return coords.reshape(-1, 63)
    if mode != "wrist":
        raise ValueError(f"Unknown feature mode {mode!r}; use one of {FEATURE_MODES}")

    is_left = X[:, 63].astype(bool)
    aspect = X[:, 64]
    coords[:, :, 0] *= aspect[:, None]                  # square pixel units
    coords -= coords[:, WRIST:WRIST + 1, :]             # wrist at origin
    size = np.linalg.norm(coords[:, MIDDLE_MCP, :2], axis=1)
    size[size < 1e-6] = 1.0
    coords /= size[:, None, None]                       # hand-size invariant
    coords[is_left, :, 0] *= -1                         # mirror left hands
    return coords.reshape(-1, 63)


class LandmarkNormalizer(BaseEstimator, TransformerMixin):
    """sklearn transformer wrapper around normalise_landmarks (stateless)."""

    def __init__(self, mode: str = "wrist"):
        self.mode = mode

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return normalise_landmarks(X, self.mode)

    def get_feature_names_out(self, input_features=None):
        return np.array(config.LANDMARK_COLS, dtype=object)
