"""Project-wide paths and constants. Edit GESTURES once the ISL signs are verified."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"              # one CSV per collection session
IMAGES_DIR = DATA_DIR / "images"        # optional: images/<label>/*.jpg
PROCESSED_DIR = DATA_DIR / "processed"
CLEAN_CSV = PROCESSED_DIR / "landmarks_clean.csv"

MODELS_DIR = ROOT / "models"
HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
FINAL_MODEL_PATH = MODELS_DIR / "vaanisetu_model.joblib"

REPORTS_DIR = ROOT / "reports"

# Proposed vocabulary. Each sign must be checked against an ISL reference
# (for example the ISLRTC dictionary) before collecting data.
GESTURES = [
    "Hello", "Thank you", "Yes", "No", "Help",
    "Please", "Sorry", "Stop", "Good", "Water",
]

NUM_LANDMARKS = 21
# x1, y1, z1, x2, y2, z2, ... x21, y21, z21  (63 features, as in the PRD)
LANDMARK_COLS = [f"{axis}{i}" for i in range(1, NUM_LANDMARKS + 1) for axis in "xyz"]
# Extra columns the feature transformer needs (handedness and frame aspect ratio).
CONTEXT_COLS = ["is_left", "aspect"]
MODEL_INPUT_COLS = LANDMARK_COLS + CONTEXT_COLS
META_COLS = ["person", "session", "source", "label"]

# Real-time defaults
CONFIDENCE_THRESHOLD = 0.60   # below this the prediction is reported as "Unknown"
SMOOTHING_WINDOW = 15         # frames in the majority vote
SMOOTHING_AGREEMENT = 0.70    # share of the window that must agree before a word is accepted
UNKNOWN = "Unknown"
