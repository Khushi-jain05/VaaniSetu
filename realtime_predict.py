"""Step 4 - Real-time gesture recognition from the webcam (OpenCV window).

Gesture -> text -> speech. Each accepted word is spoken aloud and added to the
sentence at the bottom of the window.

Usage:
    python realtime_predict.py
    python realtime_predict.py --threshold 0.7 --no-speech

Controls:
    s          speak the whole sentence
    c          clear the sentence
    BACKSPACE  remove the last word
    q          quit
"""
import argparse
import platform
import shutil
import subprocess

import cv2

from vaanisetu import config
from vaanisetu.hands import HandDetector, draw_hand, put_text
from vaanisetu.predictor import GesturePredictor, PredictionSmoother


def speak(text: str):
    """Non-blocking text-to-speech using the operating system's voice."""
    if not text:
        return
    system = platform.system()
    if system == "Darwin":
        cmd = ["say", text]
    elif system == "Windows":
        cmd = ["powershell", "-Command",
               f"Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{text.replace(chr(39), '')}')"]
    elif shutil.which("espeak"):
        cmd = ["espeak", text]
    else:
        print(f"[speech] {text}")
        return
    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threshold", type=float, help="override the saved confidence threshold")
    ap.add_argument("--window", type=int, default=config.SMOOTHING_WINDOW)
    ap.add_argument("--no-speech", action="store_true")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    predictor = GesturePredictor(threshold=args.threshold)
    smoother = PredictionSmoother(window=args.window)
    print(f"Model: {predictor.bundle['model_name']}  threshold: {predictor.threshold:.2f}  "
          f"classes: {', '.join(predictor.bundle['classes'])}")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera. Check camera permissions for your terminal.")

    sentence: list[str] = []
    with HandDetector(mode="video") as detector:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            hand = detector.detect(frame)       # detect on the un-mirrored frame
            pred = None
            if hand is not None:
                draw_hand(frame, hand)
                pred = predictor.predict(hand)
            frame = cv2.flip(frame, 1)          # mirror only for display

            word = smoother.update(pred.label if pred else None)
            if word:
                sentence.append(word)
                if not args.no_speech:
                    speak(word)

            # ---- overlay
            if pred is None:
                put_text(frame, "Show one hand to the camera", (10, 32), 0.8, (200, 200, 200))
            else:
                color = (0, 220, 0) if pred.label != config.UNKNOWN else (0, 165, 255)
                put_text(frame, f"{pred.label}  {pred.confidence:.0%}", (10, 36), 1.0, color)
                for i, (lbl, p) in enumerate(pred.top):
                    y = 70 + i * 24
                    cv2.rectangle(frame, (10, y - 14), (10 + int(160 * p), y + 4), (255, 160, 60), -1)
                    put_text(frame, f"{lbl} {p:.2f}", (176, y), 0.5)
            h = frame.shape[0]
            cv2.rectangle(frame, (0, h - 70), (frame.shape[1], h), (30, 30, 30), -1)
            put_text(frame, " ".join(sentence[-8:]) or "...", (10, h - 38), 0.8)
            put_text(frame, "s speak  c clear  backspace undo  q quit", (10, h - 12), 0.45, (180, 180, 180))
            cv2.imshow("VaaniSetu AI", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                sentence.clear()
                smoother.reset()
            elif key in (8, 127) and sentence:
                sentence.pop()
            elif key == ord("s") and not args.no_speech:
                speak(" ".join(sentence))

    cap.release()
    cv2.destroyAllWindows()
    if sentence:
        print("Sentence:", " ".join(sentence))


if __name__ == "__main__":
    main()
