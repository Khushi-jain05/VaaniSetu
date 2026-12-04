"""Step 5 - Streamlit demo interface for the trained model.

    streamlit run app.py

Live demo  : webcam -> MediaPipe landmarks -> trained classifier -> text -> browser speech.
Snapshot   : single photo via the browser (works when OpenCV cannot open the camera).
Model report: the evaluation results produced by train_models.py.
"""
import json
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from vaanisetu import config
from vaanisetu.hands import HandDetector, draw_hand
from vaanisetu.predictor import GesturePredictor, PredictionSmoother

st.set_page_config(page_title="VaaniSetu AI", page_icon="🤟", layout="wide")


@st.cache_resource
def load_predictor():
    return GesturePredictor()


def speak_js(text: str, nonce: int = 0) -> str:
    """Browser SpeechSynthesis. The nonce makes Streamlit render a fresh iframe each time."""
    return f"""<script>
    // {nonce}
    const u = new SpeechSynthesisUtterance({json.dumps(text)});
    u.lang = "en-IN";
    window.parent.speechSynthesis.cancel();
    window.parent.speechSynthesis.speak(u);
    </script>"""


def init_state():
    st.session_state.setdefault("sentence", [])
    st.session_state.setdefault("speak_nonce", 0)


def sentence_controls():
    sentence = " ".join(st.session_state.sentence)
    st.markdown("#### Recognised text")
    st.markdown(f"### {sentence or '…'}")
    c1, c2, c3 = st.columns(3)
    if c1.button("🔊 Speak", width="stretch", disabled=not sentence):
        st.session_state.speak_nonce += 1
        components.html(speak_js(sentence, st.session_state.speak_nonce), height=0)
    if c2.button("⌫ Undo", width="stretch", disabled=not sentence):
        st.session_state.sentence.pop()
        st.rerun()
    if c3.button("Clear", width="stretch", disabled=not sentence):
        st.session_state.sentence = []
        st.rerun()


def prediction_panel(placeholder, pred):
    with placeholder.container():
        if pred is None:
            st.info("No hand detected. Show one hand to the camera.")
            return
        if pred.label == config.UNKNOWN:
            st.warning(f"Unknown gesture (best guess {pred.top[0][0]}, {pred.confidence:.0%})")
        else:
            st.success(f"**{pred.label}**  ·  confidence {pred.confidence:.0%}")
        for label, p in pred.top:
            st.progress(min(max(p, 0.0), 1.0), text=f"{label}: {p:.2f}")


def live_tab(predictor):
    left, right = st.columns([3, 2])
    with right:
        run = st.toggle("Start camera", key="run_camera")
        auto_speak = st.checkbox("Speak each recognised word", value=True)
        threshold = st.slider("Confidence threshold", 0.0, 1.0, float(predictor.threshold), 0.05,
                              help="Below this the prediction is shown as Unknown.")
        window = st.slider("Smoothing window (frames)", 3, 30, config.SMOOTHING_WINDOW)
        pred_ph = st.empty()
        speech_ph = st.empty()
        sentence_controls()
    frame_ph = left.empty()

    if not run:
        frame_ph.info("Turn on **Start camera** to begin. The camera is read locally by OpenCV.")
        return

    predictor.threshold = threshold
    smoother = PredictionSmoother(window=window)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        frame_ph.error("Could not open the camera. Use the Snapshot tab instead, or check camera permissions.")
        return
    try:
        with HandDetector(mode="video") as detector:
            while st.session_state.get("run_camera"):
                ok, frame = cap.read()
                if not ok:
                    frame_ph.error("Camera stopped returning frames.")
                    break
                hand = detector.detect(frame)   # detect on the un-mirrored frame
                pred = predictor.predict(hand) if hand is not None else None
                if hand is not None:
                    draw_hand(frame, hand)
                frame = cv2.flip(frame, 1)      # mirror only for display
                word = smoother.update(pred.label if pred else None)
                if word:
                    st.session_state.sentence.append(word)
                    if auto_speak:
                        st.session_state.speak_nonce += 1
                        with speech_ph.container():
                            components.html(speak_js(word, st.session_state.speak_nonce), height=0)
                frame_ph.image(frame, channels="BGR", width="stretch")
                prediction_panel(pred_ph, pred)
                time.sleep(0.01)
    finally:
        cap.release()


def snapshot_tab(predictor):
    st.caption("Take a photo of one hand sign. Useful when the live camera is unavailable.")
    shot = st.camera_input("Gesture photo")
    if shot is None:
        return
    frame = cv2.imdecode(np.frombuffer(shot.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    with HandDetector(mode="image") as detector:
        hand = detector.detect(frame)
    pred = predictor.predict(hand) if hand is not None else None
    c1, c2 = st.columns([3, 2])
    if hand is not None:
        draw_hand(frame, hand)
    c1.image(frame, channels="BGR", width="stretch")
    with c2:
        prediction_panel(st.empty(), pred)
        if pred and pred.label != config.UNKNOWN and st.button("Add to text"):
            st.session_state.sentence.append(pred.label)
            st.rerun()


def report_tab():
    r = config.REPORTS_DIR
    summary = r / "summary.md"
    if not summary.exists():
        st.info("No evaluation yet. Run `python train_models.py`.")
        return
    comp = r / "model_comparison.csv"
    if comp.exists():
        df = pd.read_csv(comp)
        cols = st.columns(len(df))
        for col, (_, row) in zip(cols, df.iterrows()):
            col.metric(f"{row['model']} · test macro F1", f"{row['f1_macro']:.3f}",
                       help=f"Accuracy {row['accuracy']:.3f}, CV macro F1 {row['cv_f1_macro']:.3f}")
    st.markdown(summary.read_text())
    figures = [
        ("Model comparison", "model_comparison.png"),
        ("Confusion matrix: Random Forest", "confusion_matrix_random_forest.png"),
        ("Confusion matrix: KNN", "confusion_matrix_knn.png"),
        ("Random Forest tuning", "sweep_random_forest.png"),
        ("KNN tuning", "sweep_knn.png"),
        ("Landmark importance (Random Forest)", "landmark_importance.png"),
        ("Confidence threshold", "threshold_curve.png"),
        ("Dataset", "class_distribution.png"),
    ]
    for title, name in figures:
        if (r / name).exists():
            st.markdown(f"#### {title}")
            st.image(str(r / name))
    for name in ["classification_report_random_forest.txt", "classification_report_knn.txt"]:
        if (r / name).exists():
            with st.expander(name):
                st.code((r / name).read_text())


def main():
    init_state()
    st.title("VaaniSetu AI · वाणीसेतु")
    st.caption("Ishaaron ko awaaz, har dil ko alfaaz. Static ISL gesture recognition with "
               "MediaPipe hand landmarks and a scikit-learn classifier.")
    try:
        predictor = load_predictor()
    except FileNotFoundError as e:
        predictor = None
        st.warning(str(e))

    tabs = st.tabs(["Live demo", "Snapshot", "Model report"])
    with tabs[0]:
        if predictor:
            b = predictor.bundle
            st.caption(f"Model: **{b['model_name']}** · test macro F1 {b['test_metrics']['f1_macro']:.3f} · "
                       f"{len(b['classes'])} gestures · trained {b['trained_at']}")
            live_tab(predictor)
    with tabs[1]:
        if predictor:
            snapshot_tab(predictor)
    with tabs[2]:
        report_tab()


main()
