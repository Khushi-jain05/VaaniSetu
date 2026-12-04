"""Step 5 - Streamlit demo interface for the trained model.

    streamlit run app.py

Live demo  : browser camera (WebRTC) -> MediaPipe landmarks -> trained classifier
             -> text -> browser speech. Works locally and when hosted online.
Snapshot   : a single photo, for networks where live video cannot connect.
Model report: the evaluation results produced by train_models.py.
"""
import json
import queue
import threading
import time

import av
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

from vaanisetu import config
from vaanisetu.hands import HandDetector, draw_hand
from vaanisetu.predictor import GesturePredictor, PredictionSmoother

st.set_page_config(page_title="VaaniSetu AI", page_icon="🤟", layout="wide")


@st.cache_resource
def _load_predictor(model_mtime: float):
    return GesturePredictor()


def load_predictor():
    """Cached per model file version, so a retrained model is picked up automatically."""
    path = config.FINAL_MODEL_PATH
    if not path.exists():
        raise FileNotFoundError("No trained model yet. Run `python train_models.py`, "
                                "then commit models/vaanisetu_model.joblib to use it online.")
    return _load_predictor(path.stat().st_mtime)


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


def show_sentence(placeholder):
    sentence = " ".join(st.session_state.sentence)
    placeholder.markdown(f"#### Recognised text\n### {sentence or '…'}")


def sentence_controls():
    sentence = " ".join(st.session_state.sentence)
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


class SignProcessor(VideoProcessorBase):
    """Runs in streamlit-webrtc's worker thread, once per video frame from the browser.

    Browser camera frames arrive un-mirrored, so detection follows the project
    convention; the frame is mirrored only for display.
    """

    def __init__(self, predictor: GesturePredictor):
        self.predictor = predictor
        self.detector = HandDetector(mode="video")
        self.threshold = predictor.threshold
        self.smoother = PredictionSmoother()
        self.lock = threading.Lock()
        self.latest = None                 # latest Prediction (None = no hand)
        self.words: queue.Queue[str] = queue.Queue()

    def set_options(self, threshold: float, window: int):
        with self.lock:
            self.threshold = threshold
            if window != self.smoother.window:
                self.smoother = PredictionSmoother(window=window)

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        hand = self.detector.detect(img)
        with self.lock:
            pred = self.predictor.predict(hand, self.threshold) if hand is not None else None
            word = self.smoother.update(pred.label if pred else None)
            self.latest = pred
        if word:
            self.words.put(word)
        if hand is not None:
            draw_hand(img, hand)
        return av.VideoFrame.from_ndarray(cv2.flip(img, 1), format="bgr24")

    def on_ended(self):
        self.detector.close()


def rtc_configuration() -> dict:
    """STUN by default. A TURN server can be added in Streamlit secrets as
    ice_servers = [{urls = [...], username = "...", credential = "..."}]
    for networks that block direct WebRTC connections."""
    servers = [{"urls": ["stun:stun.l.google.com:19302"]}]
    try:
        servers = list(st.secrets.get("ice_servers", [])) or servers
    except Exception:   # no secrets file
        pass
    return {"iceServers": servers}


def live_tab(predictor):
    left, right = st.columns([3, 2])
    with left:
        ctx = webrtc_streamer(
            key="vaanisetu-live",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=rtc_configuration(),
            media_stream_constraints={"video": {"width": {"ideal": 640}, "height": {"ideal": 480}},
                                      "audio": False},
            video_processor_factory=lambda: SignProcessor(predictor),
            async_processing=True,
            translations={"start": "Start camera", "stop": "Stop camera"},
        )
        st.caption("Press **Start camera** and allow camera access in your browser. "
                   "Video is sent to the app only to find hand landmarks; nothing is recorded or saved.")
    with right:
        auto_speak = st.checkbox("Speak each recognised word", value=True)
        threshold = st.slider("Confidence threshold", 0.0, 1.0, float(predictor.threshold), 0.05,
                              help="Below this the prediction is shown as Unknown.")
        window = st.slider("Smoothing window (frames)", 3, 30, config.SMOOTHING_WINDOW,
                           help="How many frames must mostly agree before a word is accepted.")
        pred_ph = st.empty()
        speech_ph = st.empty()
        sentence_ph = st.empty()
        sentence_controls()

    show_sentence(sentence_ph)
    if not ctx.state.playing:
        pred_ph.info("Press **Start camera** to begin.")
        return

    # Poll the video thread and update the panel until the camera is stopped.
    while ctx.state.playing:
        proc = ctx.video_processor
        if proc is None:
            time.sleep(0.1)
            continue
        proc.set_options(threshold, window)
        new_words = []
        while not proc.words.empty():
            new_words.append(proc.words.get_nowait())
        if new_words:
            st.session_state.sentence.extend(new_words)
            show_sentence(sentence_ph)
            if auto_speak:
                st.session_state.speak_nonce += 1
                with speech_ph.container():
                    components.html(speak_js(" ".join(new_words), st.session_state.speak_nonce), height=0)
        with proc.lock:
            pred = proc.latest
        prediction_panel(pred_ph, pred)
        time.sleep(0.15)


def snapshot_tab(predictor):
    st.caption("Take a photo of one hand sign. Use this if the live camera does not connect "
               "(some office or college networks block live video).")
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

    if predictor:
        with st.expander("How to use · about this prototype"):
            st.markdown(
                f"""
1. Open **Live demo**, press **Start camera** and allow camera access.
2. Hold **one hand** clearly in view and make a sign. Hold it still for about half a second.
3. The recognised word appears as text and is spoken aloud. Use **Speak**, **Undo** and **Clear** below it.

**Signs it knows:** {", ".join(predictor.bundle["classes"])}

VaaniSetu AI is a student learning prototype. It recognises a small set of static,
one-hand signs, so it is not a full Indian Sign Language translator and should not be
relied on for important communication. Camera video is processed only to find hand
landmarks; it is not recorded or stored.
""")

    tabs = st.tabs(["Live demo", "Snapshot", "Model report"])
    # The live tab runs a polling loop while the camera is on, so fill the other tabs first.
    with tabs[1]:
        if predictor:
            snapshot_tab(predictor)
    with tabs[2]:
        report_tab()
    with tabs[0]:
        if predictor:
            b = predictor.bundle
            st.caption(f"Model: **{b['model_name']}** · test macro F1 {b['test_metrics']['f1_macro']:.3f} · "
                       f"{len(b['classes'])} gestures · trained {b['trained_at']}")
            live_tab(predictor)

main()
