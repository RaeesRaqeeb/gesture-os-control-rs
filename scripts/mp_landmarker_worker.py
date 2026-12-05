#!/usr/bin/env python3
"""MediaPipe Tasks hand-landmarker worker for gesture-os-session.

Binary protocol on stdin/stdout (little-endian):
  Request:  b"FRAM" + u32 width + u32 height + u32 nbytes + RGB888 bytes
  Response: b"HAND" + u32 json_len + utf-8 JSON

JSON shape:
  {"hands":[{"label":"Left"|"Right","score":0.9,
             "norm":[[x,y,z]*21],"px":[[x,y]*21]}, ...]}

Raw MediaPipe handedness is returned (no selfie swap). The Rust session flips
the frame horizontally and applies selfie_hand_label after detect.
"""

from __future__ import annotations

import json
import os
import struct
import sys
import time
from pathlib import Path


def _read_exact(n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sys.stdin.buffer.read(n - len(buf))
        if not chunk:
            raise EOFError("stdin closed")
        buf.extend(chunk)
    return bytes(buf)


def _write_msg(payload: bytes) -> None:
    sys.stdout.buffer.write(b"HAND" + struct.pack("<I", len(payload)) + payload)
    sys.stdout.buffer.flush()


def main() -> int:
    model = Path(os.environ.get("GESTURE_MODEL_TASK", "")).expanduser()
    if not model.is_file():
        # Default: models/hand_landmarker.task next to repo root when run from scripts/
        here = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"
        model = here
    if not model.is_file():
        _write_msg(
            json.dumps({"error": f"model not found: {model}", "hands": []}).encode()
        )
        return 2

    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)
    last_ts = -1

    # Ready banner so the parent can wait without racing the first frame.
    _write_msg(json.dumps({"ready": True, "model": str(model), "hands": []}).encode())

    try:
        while True:
            magic = _read_exact(4)
            if magic != b"FRAM":
                _write_msg(json.dumps({"error": "bad magic", "hands": []}).encode())
                return 3
            width, height, nbytes = struct.unpack("<III", _read_exact(12))
            raw = _read_exact(nbytes)
            if width == 0 or height == 0 or nbytes != width * height * 3:
                _write_msg(
                    json.dumps(
                        {"error": "bad frame size", "hands": [], "w": width, "h": height}
                    ).encode()
                )
                continue

            rgb = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()
            ts = max(int(time.monotonic() * 1000), last_ts + 1)
            last_ts = ts
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = landmarker.detect_for_video(image, ts)

            hands = []
            handedness_items = res.handedness or []
            landmarks_items = res.hand_landmarks or []
            for handedness, landmarks in zip(handedness_items, landmarks_items):
                cat = handedness[0]
                label = cat.category_name
                if label not in ("Left", "Right"):
                    # MediaPipe sometimes returns lower-case
                    low = label.lower()
                    if low == "left":
                        label = "Left"
                    elif low == "right":
                        label = "Right"
                    else:
                        continue
                norm = [[float(p.x), float(p.y), float(p.z)] for p in landmarks]
                px = [[float(p.x) * width, float(p.y) * height] for p in landmarks]
                hands.append(
                    {
                        "label": label,
                        "score": float(cat.score),
                        "norm": norm,
                        "px": px,
                    }
                )
            _write_msg(json.dumps({"hands": hands}).encode())
    except EOFError:
        return 0
    finally:
        try:
            landmarker.close()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
