"""Real-time prediction: trained model + confidence threshold + temporal smoothing."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

import joblib
import pandas as pd

from . import config
from .hands import HandResult


@dataclass
class Prediction:
    label: str            # gesture name or config.UNKNOWN
    confidence: float     # probability of the top class
    top: list             # [(label, probability), ...] best three


class GesturePredictor:
    """Loads the saved model bundle and predicts from a HandResult."""

    def __init__(self, path=config.FINAL_MODEL_PATH, threshold: float | None = None):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Train a model first: python train_models.py")
        bundle = joblib.load(path)
        self.bundle = bundle
        self.pipeline = bundle["pipeline"]
        self.columns = bundle["input_columns"]
        self.threshold = bundle["threshold"] if threshold is None else threshold

    def predict(self, hand: HandResult, threshold: float | None = None) -> Prediction:
        """`threshold` overrides the default for this call only (the predictor may be
        shared between app users, so per-user settings must not be stored on it)."""
        # Same column order and feature preparation as training (normaliser is in the pipeline).
        X = pd.DataFrame([hand.to_row()])[self.columns]
        proba = self.pipeline.predict_proba(X)[0]
        ranked = sorted(zip(self.pipeline.classes_, proba), key=lambda t: -t[1])
        label, conf = ranked[0]
        if conf < (self.threshold if threshold is None else threshold):
            label = config.UNKNOWN
        return Prediction(str(label), float(conf), [(str(l), float(p)) for l, p in ranked[:3]])


class PredictionSmoother:
    """Turns noisy per-frame predictions into stable words.

    A word is accepted when at least `agreement` of the last `window` frames agree
    on it. The same word is not accepted again until the hand changes gesture or
    leaves the frame, which prevents "Hello Hello Hello ...".
    """

    def __init__(self, window=config.SMOOTHING_WINDOW, agreement=config.SMOOTHING_AGREEMENT):
        self.window = window
        self.agreement = agreement
        self.history: deque[str] = deque(maxlen=window)
        self.last_committed: str | None = None

    def update(self, label: str | None) -> str | None:
        """Feed one frame's label (None when no hand). Returns a newly accepted word or None."""
        self.history.append(label or "")
        if len(self.history) < self.window:
            return None
        top, count = Counter(self.history).most_common(1)[0]
        if count / self.window < self.agreement:
            return None
        if top in ("", config.UNKNOWN):
            self.last_committed = None   # hand gone or unclear: allow the same word again later
            return None
        if top == self.last_committed:
            return None
        self.last_committed = top
        return top

    @property
    def stable_label(self) -> str | None:
        if not self.history:
            return None
        top, count = Counter(self.history).most_common(1)[0]
        return top if top and count / len(self.history) >= self.agreement else None

    def reset(self):
        self.history.clear()
        self.last_committed = None
