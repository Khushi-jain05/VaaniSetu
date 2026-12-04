"""Step 1 (alternative) - Build landmark rows from a folder of labelled images.

Expected layout (folder name = gesture label):
    data/images/<person>/<label>/*.jpg|png

Images are used as they are (not mirrored). Left hands are mirrored later by the
feature normaliser, so photos and webcam samples end up in the same frame.

Usage:
    python extract_from_images.py
    python extract_from_images.py --root path/to/images
"""
import argparse
import csv
from pathlib import Path

import cv2

from vaanisetu import config
from vaanisetu.hands import HandDetector

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(config.IMAGES_DIR))
    ap.add_argument("--out", default=str(config.RAW_DIR / "images.csv"))
    args = ap.parse_args()

    root = Path(args.root)
    images = sorted(p for p in root.glob("*/*/*") if p.suffix.lower() in IMAGE_EXT)
    if not images:
        raise SystemExit(f"No images found under {root}/<person>/<label>/")

    fields = config.META_COLS + ["handedness", "hand_score", "file"] + config.MODEL_INPUT_COLS
    ok, missed = 0, []
    with open(args.out, "w", newline="") as f, HandDetector(mode="image") as detector:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for path in images:
            person, label = path.parent.parent.name, path.parent.name
            frame = cv2.imread(str(path))
            hand = detector.detect(frame) if frame is not None else None
            if hand is None:
                missed.append(path)
                continue
            row = hand.to_row()
            row.update(person=person, session=f"{person}_images", source="image", label=label,
                       handedness=hand.handedness, hand_score=round(hand.score, 4),
                       file=str(path.relative_to(root)))
            writer.writerow(row)
            ok += 1

    print(f"Extracted landmarks from {ok}/{len(images)} images -> {args.out}")
    if missed:
        print(f"No hand detected in {len(missed)} images, for example:")
        for p in missed[:10]:
            print("  ", p)


if __name__ == "__main__":
    main()
