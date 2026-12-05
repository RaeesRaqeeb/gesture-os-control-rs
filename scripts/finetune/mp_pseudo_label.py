#!/usr/bin/env python3
"""Pseudo-label collected frames with MediaPipe → Ultralytics YOLO-pose labels.

Input:  data/personal_hands/raw/images/*.jpg
Output: data/personal_hands/dataset/{images,labels}/{train,val}/
        data/personal_hands/hand_keypoints.yaml

Label format (one line per hand):
  0 cx cy w h  kpt0_x kpt0_y v0 ... kpt20_x kpt20_y v20
All values normalized to [0,1]. Visibility v is 2 if MediaPipe returned the tip.

Example:
  GESTURE_MP_PYTHON=/home/raqeeb/Mouse\\ controller/.venv/bin/python \\
    $GESTURE_MP_PYTHON scripts/finetune/mp_pseudo_label.py
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np


def _bbox_from_kpts(xs: np.ndarray, ys: np.ndarray, w: int, h: int, margin: float = 0.08):
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    bw = max(x1 - x0, 1.0)
    bh = max(y1 - y0, 1.0)
    x0 -= bw * margin
    y0 -= bh * margin
    x1 += bw * margin
    y1 += bh * margin
    x0 = max(0.0, x0)
    y0 = max(0.0, y0)
    x1 = min(float(w - 1), x1)
    y1 = min(float(h - 1), y1)
    cx = ((x0 + x1) / 2.0) / w
    cy = ((y0 + y1) / 2.0) / h
    nw = (x1 - x0) / w
    nh = (y1 - y0) / h
    return cx, cy, nw, nh


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-score", type=float, default=0.5)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[2]
    raw = args.raw or (root / "data" / "personal_hands" / "raw" / "images")
    out = args.out or (root / "data" / "personal_hands" / "dataset")
    model = args.model or (root / "models" / "hand_landmarker.task")
    if not model.is_file():
        print(f"ERROR: MediaPipe model missing: {model}", flush=True)
        return 2
    images = sorted(
        [p for p in raw.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )
    if not images:
        print(f"ERROR: no images in {raw} — run collect_hand_frames.py first", flush=True)
        return 1

    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions
    import mediapipe as mp

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)

    # Fresh dataset dirs
    if out.exists():
        shutil.rmtree(out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)

    rng = random.Random(args.seed)
    labeled = []
    skipped = 0

    for img_path in images:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            skipped += 1
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_image)
        if not result.hand_landmarks:
            skipped += 1
            continue

        lines = []
        for hand_lms, handedness in zip(result.hand_landmarks, result.handedness):
            score = float(handedness[0].score) if handedness else 1.0
            if score < args.min_score:
                continue
            xs = np.array([lm.x * w for lm in hand_lms], dtype=np.float64)
            ys = np.array([lm.y * h for lm in hand_lms], dtype=np.float64)
            cx, cy, bw, bh = _bbox_from_kpts(xs, ys, w, h)
            parts = [f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"]
            for i, lm in enumerate(hand_lms):
                # MediaPipe presence → YOLO visibility (2 = labeled)
                v = 2
                parts.append(f"{lm.x:.6f} {lm.y:.6f} {v}")
            lines.append(" ".join(parts))

        if not lines:
            skipped += 1
            continue
        labeled.append((img_path, "\n".join(lines) + "\n"))

    if not labeled:
        print("ERROR: MediaPipe labeled 0 images", flush=True)
        return 3

    rng.shuffle(labeled)
    n_val = max(1, int(len(labeled) * args.val_frac)) if len(labeled) >= 7 else max(
        1, len(labeled) // 5
    )
    val_items = labeled[:n_val]
    train_items = labeled[n_val:]
    if not train_items:
        train_items, val_items = val_items[:-1], val_items[-1:]

    def _write(items, split: str) -> int:
        n = 0
        for img_path, label_txt in items:
            stem = img_path.stem
            dst_img = out / "images" / split / f"{stem}{img_path.suffix.lower()}"
            dst_lbl = out / "labels" / split / f"{stem}.txt"
            shutil.copy2(img_path, dst_img)
            dst_lbl.write_text(label_txt)
            n += 1
        return n

    n_train = _write(train_items, "train")
    n_val_out = _write(val_items, "val")

    yaml_path = root / "data" / "personal_hands" / "hand_keypoints.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(
        f"""# Personal hand-pose dataset (MediaPipe pseudo-labels, MediaPipe kpt order)
path: {out.resolve()}
train: images/train
val: images/val

kpt_shape: [21, 3]
flip_idx: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]

names:
  0: hand
"""
    )

    print(
        f"Labeled {n_train} train + {n_val_out} val "
        f"(skipped {skipped} empty/low-score). yaml={yaml_path}",
        flush=True,
    )
    print("Next: ./scripts/finetune/train_yolo_hand.sh", flush=True)
    try:
        landmarker.close()
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
