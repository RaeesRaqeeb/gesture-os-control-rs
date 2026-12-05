#!/usr/bin/env python3
"""Collect webcam frames for personal YOLO hand-pose fine-tuning.

Guided poses (right hand = pointer, left = OK/system). Saves JPEGs under
data/personal_hands/raw/images/. Next: mp_pseudo_label.py

Controls:
  SPACE  — save current frame
  n / →  — next pose prompt
  q      — quit

Example:
  /home/raqeeb/Mouse\\ controller/.venv/bin/python \\
    scripts/finetune/collect_hand_frames.py --camera 0
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

# Priority poses first (weak spots from probe). Appends into raw/images/ —
# never deletes previous captures.
POSES = [
    # --- focus set for next fine-tune round ---
    (
        "right_middle",
        "RIGHT-CLICK: INDEX tip UP/away, thumb+MIDDLE touching (not index!)",
    ),
    (
        "right_pinch",
        "LEFT-CLICK: pinch thumb + INDEX (middle not on thumb)",
    ),
    (
        "right_release",
        "RIGHT open after pinch (click release / end drag)",
    ),
    (
        "left_ok",
        "LEFT OK: thumb+index ring, middle+ring+pinky UP",
    ),
    (
        "left_open",
        "LEFT open flat palm (app switch) — tips far apart",
    ),
    (
        "left_index",
        "LEFT index ONLY pointed up (tabs/workspace)",
    ),
    # --- keep coverage ---
    ("right_open", "RIGHT hand open, fingers spread (pointer idle)"),
    ("right_scroll", "RIGHT: index + middle up, ring+pinky down (scroll)"),
    ("left_fist", "LEFT fist"),
    ("left_peace", "LEFT peace (index+middle)"),
    ("both", "BOTH hands visible (right open + left OK)"),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output dir for images (default: <repo>/data/personal_hands/raw/images)",
    )
    ap.add_argument("--mirror", action="store_true", default=True, help="Mirror preview (selfie)")
    ap.add_argument("--no-mirror", action="store_false", dest="mirror")
    ap.add_argument("--every-n", type=int, default=0, help="Auto-save every N frames (0=manual only)")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[2]
    out_dir = args.out or (root / "data" / "personal_hands" / "raw" / "images")
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"ERROR: cannot open camera {args.camera}", flush=True)
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    pose_i = 0
    saved = 0
    frame_i = 0
    print("Collecting →", out_dir)
    print("SPACE=save  n=next pose  q=quit")
    print("Pose:", POSES[pose_i][0], "—", POSES[pose_i][1], flush=True)

    while True:
        ok, frame = cap.read()
        if not ok:
            print("camera read failed", flush=True)
            break
        frame_i += 1
        view = cv2.flip(frame, 1) if args.mirror else frame
        # Save the same orientation the session uses (mirrored), so labels match live.
        to_save = view

        pose_id, prompt = POSES[pose_i]
        overlay = view.copy()
        cv2.putText(
            overlay,
            f"{pose_id}: {prompt}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 180),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            overlay,
            f"saved={saved}  SPACE=save  n=next  q=quit",
            (12, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
        cv2.imshow("collect_hand_frames", overlay)

        key = cv2.waitKey(1) & 0xFF
        do_save = key == ord(" ")
        if args.every_n > 0 and frame_i % args.every_n == 0:
            do_save = True
        if do_save:
            ts = time.strftime("%Y%m%d_%H%M%S")
            name = f"{pose_id}_{ts}_{saved:05d}.jpg"
            path = out_dir / name
            cv2.imwrite(str(path), to_save)
            saved += 1
            print("saved", path.name, flush=True)
        if key in (ord("n"), 83):  # n or right arrow
            pose_i = (pose_i + 1) % len(POSES)
            print("Pose:", POSES[pose_i][0], "—", POSES[pose_i][1], flush=True)
        if key in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Done. {saved} images in {out_dir}")
    print("Next: python scripts/finetune/mp_pseudo_label.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
