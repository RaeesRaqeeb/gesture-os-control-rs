#!/usr/bin/env python3
"""Layer A compare: MediaPipe vs YOLO ONNX landmarks on the same still image(s).

Draws side-by-side overlays and prints detect timings.

  "/home/raqeeb/Mouse controller/.venv/bin/python" \\
    scripts/debug/compare_mp_yolo.py \\
    --yolo models/best.onnx \\
    --images data/personal_hands/raw/images/left_ok_*.jpg \\
    --out-dir probe-out/compare
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


def draw_hand(img, lms_xy, color):
    for a, b in HAND_EDGES:
        pa, pb = lms_xy[a], lms_xy[b]
        cv2.line(img, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), color, 2)
    for i, p in enumerate(lms_xy):
        r = 5 if i in (4, 8, 12, 16, 20) else 3
        cv2.circle(img, (int(p[0]), int(p[1])), r, color, -1)


def letterbox_nchw(bgr, size: int):
    h, w = bgr.shape[:2]
    r = min(size / w, size / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_x = (size - nw) // 2
    pad_y = (size - nh) // 2
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    nchw = np.transpose(rgb, (2, 0, 1))[None, ...]
    return nchw, r, pad_x, pad_y


def yolo_detect(session, bgr, conf_th=0.25):
    inp = session.get_inputs()[0]
    # shape [1,3,S,S]
    size = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 416
    nchw, ratio, pad_x, pad_y = letterbox_nchw(bgr, size)
    t0 = time.perf_counter()
    out = session.run(None, {inp.name: nchw})[0]
    ms = (time.perf_counter() - t0) * 1000
    # out: [1,300,69] or [1,69,300]
    arr = np.asarray(out)
    if arr.ndim == 3 and arr.shape[-1] == 69:
        rows = arr[0]
    elif arr.ndim == 3 and arr.shape[1] == 69:
        rows = arr[0].T
    else:
        raise RuntimeError(f"unexpected YOLO output shape {arr.shape}")
    h, w = bgr.shape[:2]
    hands = []
    for row in rows:
        conf = float(row[4])
        if conf < conf_th:
            continue
        kps = []
        for i in range(21):
            kx, ky = float(row[6 + i * 3]), float(row[6 + i * 3 + 1])
            ox = (kx - pad_x) / ratio
            oy = (ky - pad_y) / ratio
            kps.append([float(np.clip(ox, 0, w - 1)), float(np.clip(oy, 0, h - 1))])
        # crude L/R by palm x
        palm_x = (kps[0][0] + kps[5][0] + kps[9][0] + kps[13][0] + kps[17][0]) / 5.0
        label = "right" if palm_x >= w / 2 else "left"
        hands.append({"label": label, "score": conf, "lms": kps})
        if len(hands) >= 2:
            break
    hands.sort(key=lambda h: -h["score"])
    return hands, ms


def mp_detect(landmarker, bgr, ts_ms: int):
    import mediapipe as mp
    from mediapipe.tasks.python.vision.core import image as mp_image

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    image = mp_image.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    t0 = time.perf_counter()
    res = landmarker.detect_for_video(image, ts_ms)
    ms = (time.perf_counter() - t0) * 1000
    h, w = bgr.shape[:2]
    hands = []
    if not res.hand_landmarks:
        return hands, ms
    handed = res.handedness or []
    for i, lms in enumerate(res.hand_landmarks):
        label = "left"
        score = 0.0
        if i < len(handed) and handed[i]:
            cat = handed[i][0]
            label = cat.category_name.lower()
            score = float(cat.score)
        xy = [[lm.x * w, lm.y * h] for lm in lms]
        hands.append({"label": label, "score": score, "lms": xy})
    return hands, ms


def open_mp(model_task: Path):
    try:
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core import base_options
    except ModuleNotFoundError as e:
        raise SystemExit(
            "mediapipe not installed in this Python.\n"
            "  .venv-yolo/bin/python -m pip install mediapipe opencv-python-headless\n"
            "Or YOLO-only: add --no-mp\n"
            f"Original error: {e}"
        ) from e

    if not model_task.is_file():
        raise SystemExit(f"MediaPipe task model missing: {model_task}")

    opts = vision.HandLandmarkerOptions(
        base_options=base_options.BaseOptions(model_asset_path=str(model_task)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
    return vision.HandLandmarker.create_from_options(opts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", required=True, help="YOLO26 hand-pose ONNX")
    ap.add_argument("--mp-task", default="models/hand_landmarker.task")
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--out-dir", default="probe-out/compare")
    ap.add_argument("--no-mp", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import onnxruntime as ort

    yolo = ort.InferenceSession(args.yolo, providers=["CPUExecutionProvider"])
    mp_lm = None
    if not args.no_mp:
        mp_lm = open_mp(Path(args.mp_task))

    paths = []
    for p in args.images:
        path = Path(p)
        if path.is_dir():
            paths.extend(sorted(path.glob("*.jpg")))
            paths.extend(sorted(path.glob("*.png")))
        else:
            paths.append(path)

    summary = []
    ts = 0
    for path in paths:
        bgr = cv2.imread(str(path))
        if bgr is None:
            print("skip", path)
            continue
        y_hands, y_ms = yolo_detect(yolo, bgr)
        left = bgr.copy()
        for h in y_hands:
            draw_hand(left, h["lms"], (0, 165, 255))
        cv2.putText(
            left,
            f"YOLO {y_ms:.1f}ms n={len(y_hands)}",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 165, 255),
            2,
        )

        right = bgr.copy()
        m_ms = None
        m_hands = []
        if mp_lm is not None:
            m_hands, m_ms = mp_detect(mp_lm, bgr, ts)
            ts += 33
            for h in m_hands:
                draw_hand(right, h["lms"], (80, 220, 80))
            cv2.putText(
                right,
                f"MP {m_ms:.1f}ms n={len(m_hands)}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (80, 220, 80),
                2,
            )
        else:
            cv2.putText(right, "MP skipped", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 180, 180), 2)

        combo = np.hstack([left, right])
        out = out_dir / f"{path.stem}_compare.jpg"
        cv2.imwrite(str(out), combo)
        row = {
            "image": str(path),
            "overlay": str(out),
            "yolo_ms": round(y_ms, 1),
            "yolo_hands": [{"label": h["label"], "score": round(h["score"], 3)} for h in y_hands],
            "mp_ms": None if m_ms is None else round(m_ms, 1),
            "mp_hands": [{"label": h["label"], "score": round(h["score"], 3)} for h in m_hands],
        }
        summary.append(row)
        print(
            f"{path.name}: yolo {y_ms:.1f}ms n={len(y_hands)} | "
            f"mp {m_ms if m_ms is not None else '-'}ms n={len(m_hands)} → {out}"
        )

    if mp_lm is not None:
        mp_lm.close()
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("wrote", out_dir / "summary.json")


if __name__ == "__main__":
    main()
