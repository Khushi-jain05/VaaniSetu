"""Step 1 - Dataset collection from the webcam.

Records MediaPipe hand landmarks for each gesture and saves them with labels to
data/raw/<person>_<session>.csv. Every collection run is a separate session, so
the training script can keep people/sessions apart in train and test sets.

Usage:
    python collect_data.py --person khushi
    python collect_data.py --person friend1 --samples 150 --gestures Hello Yes No

Controls (in the camera window):
    SPACE  start / pause recording the current gesture
    n / p  next / previous gesture
    q      save and quit

Tips for a better dataset: vary lighting, distance, angle and hand position a little
while recording, and collect from as many different people as possible.
"""
import argparse
import csv
from datetime import datetime

import cv2

from vaanisetu import config
from vaanisetu.hands import HandDetector, draw_hand, put_text


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--person", required=True, help="ID of the person signing, e.g. p01 or a first name")
    ap.add_argument("--session", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    ap.add_argument("--samples", type=int, default=200, help="samples to record per gesture")
    ap.add_argument("--gestures", nargs="+", default=config.GESTURES)
    ap.add_argument("--every", type=int, default=2, help="keep every n-th frame (reduces near-duplicates)")
    ap.add_argument("--camera", type=int, default=0)
    return ap.parse_args()


def main():
    args = parse_args()
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.RAW_DIR / f"{args.person}_{args.session}.csv"
    fields = config.META_COLS + ["handedness", "hand_score"] + config.MODEL_INPUT_COLS

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera. Check camera permissions for your terminal.")

    counts = {g: 0 for g in args.gestures}
    idx, recording, frame_no = 0, False, 0

    with open(out_path, "w", newline="") as f, HandDetector(mode="video") as detector:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gesture = args.gestures[idx]
            hand = detector.detect(frame)       # detect on the un-mirrored frame
            frame_no += 1

            if hand is not None:
                draw_hand(frame, hand)
                if recording and counts[gesture] < args.samples and frame_no % args.every == 0:
                    row = hand.to_row()
                    row.update(person=args.person, session=args.session, source="webcam",
                               label=gesture, handedness=hand.handedness,
                               hand_score=round(hand.score, 4))
                    writer.writerow(row)
                    counts[gesture] += 1

            frame = cv2.flip(frame, 1)          # mirror only for display

            if recording and counts[gesture] >= args.samples:
                recording = False   # done with this gesture; press n for the next

            status = "REC" if recording else "paused"
            color = (0, 0, 255) if recording else (200, 200, 200)
            put_text(frame, f"[{idx + 1}/{len(args.gestures)}] {gesture}", (10, 30), 0.9)
            put_text(frame, f"{counts[gesture]}/{args.samples}  {status}", (10, 62), 0.7, color)
            put_text(frame, "no hand" if hand is None else hand.handedness, (10, 92), 0.6)
            put_text(frame, "SPACE rec/pause  n/p next/prev  q quit", (10, frame.shape[0] - 15), 0.5)
            cv2.imshow("VaaniSetu - collect", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                recording = not recording
            elif key == ord("n"):
                idx, recording = (idx + 1) % len(args.gestures), False
            elif key == ord("p"):
                idx, recording = (idx - 1) % len(args.gestures), False

    cap.release()
    cv2.destroyAllWindows()
    total = sum(counts.values())
    print(f"\nSaved {total} samples to {out_path}")
    for g, c in counts.items():
        print(f"  {g:<12} {c}")
    if total == 0:
        out_path.unlink(missing_ok=True)
        print("No samples recorded; removed the empty file.")


if __name__ == "__main__":
    main()
