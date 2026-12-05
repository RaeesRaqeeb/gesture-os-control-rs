#!/usr/bin/env python3
"""A/B bench two YOLO hand-pose ONNX models on the same stills.

Reports inference speed (ORT run ms) and detect quality (hands, score).

  .venv-yolo/bin/python scripts/debug/bench_onnx_models.py \\
    --old models/yolo26_hand_pose_416.onnx \\
    --new models/best.onnx \\
    --images data/personal_hands/raw/images \\
    --limit 200

Same imgsz (both 416 or both 320) = fair speed compare.
Different imgsz (320 vs 416) will make the smaller one look faster.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np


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


def session_imgsz(session) -> int:
    shape = session.get_inputs()[0].shape
    # [1,3,S,S] or dynamic
    try:
        return int(shape[2])
    except (TypeError, ValueError):
        return 416


def detect(session, bgr, conf_th: float = 0.25):
    inp = session.get_inputs()[0]
    size = session_imgsz(session)
    nchw, ratio, pad_x, pad_y = letterbox_nchw(bgr, size)
    t0 = time.perf_counter()
    out = session.run(None, {inp.name: nchw})[0]
    ms = (time.perf_counter() - t0) * 1000.0
    arr = np.asarray(out)
    if arr.ndim == 3 and arr.shape[-1] == 69:
        rows = arr[0]
    elif arr.ndim == 3 and arr.shape[1] == 69:
        rows = arr[0].T
    else:
        raise RuntimeError(f"unexpected output shape {arr.shape}")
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
        tip_i, tip_t = np.array(kps[8]), np.array(kps[4])
        tip_m = np.array(kps[12])
        palm = np.linalg.norm(np.array(kps[0]) - np.array(kps[9])) + 1e-6
        hands.append(
            {
                "score": conf,
                "pinch_index": float(np.linalg.norm(tip_i - tip_t) / palm),
                "pinch_middle": float(np.linalg.norm(tip_m - tip_t) / palm),
            }
        )
        if len(hands) >= 2:
            break
    hands.sort(key=lambda x: -x["score"])
    return hands, ms


def collect_images(patterns: list[str], limit: int, seed: int) -> list[Path]:
    paths: list[Path] = []
    for p in patterns:
        path = Path(p)
        if path.is_dir():
            paths.extend(sorted(path.glob("*.jpg")))
            paths.extend(sorted(path.glob("*.png")))
        else:
            # allow shell-expanded globs already passed as files
            if any(c in p for c in "*?["):
                paths.extend(sorted(Path().glob(p)))
            else:
                paths.append(path)
    # unique, existing
    uniq = []
    seen = set()
    for p in paths:
        rp = p.resolve()
        if rp in seen or not p.is_file():
            continue
        seen.add(rp)
        uniq.append(p)
    rng = random.Random(seed)
    if limit > 0 and len(uniq) > limit:
        uniq = rng.sample(uniq, limit)
    return sorted(uniq)


def pct(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    i = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[i]


def providers_for(device: str):
    import onnxruntime as ort

    if device in ("cuda", "gpu"):
        try:
            ort.preload_dlls()
        except Exception as e:
            print(f"preload_dlls warning: {e}")
        avail = ort.get_available_providers()
        if "CUDAExecutionProvider" not in avail:
            raise SystemExit(
                f"CUDAExecutionProvider not in {avail} — "
                "pip/uv install 'onnxruntime-gpu[cuda,cudnn]' and check nvidia-smi"
            )
        return [("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def bench_one(
    name: str,
    onnx: Path,
    images: list[Path],
    warmup: int,
    conf: float,
    device: str = "cpu",
):
    import onnxruntime as ort

    print(f"\n==> {name}: {onnx}")
    providers = providers_for(device)
    sess = ort.InferenceSession(str(onnx), providers=providers)
    size = session_imgsz(sess)
    print(
        f"    input imgsz={size}  images={len(images)}  warmup={warmup}  "
        f"device={device}  providers={sess.get_providers()}"
    )

    # warmup (not timed in stats)
    for path in images[: max(1, min(warmup, len(images)))]:
        bgr = cv2.imread(str(path))
        if bgr is not None:
            detect(sess, bgr, conf)

    times: list[float] = []
    n_hands = 0
    n_empty = 0
    scores: list[float] = []
    per_pose: dict[str, dict] = {}

    for path in images:
        bgr = cv2.imread(str(path))
        if bgr is None:
            continue
        hands, ms = detect(sess, bgr, conf)
        times.append(ms)
        pose = path.name.rsplit("_", 2)[0] if "_" in path.name else "misc"
        # better pose prefix: strip trailing _YYYYMMDD_...
        for pref in (
            "right_middle",
            "right_release",
            "right_pinch",
            "right_scroll",
            "right_open",
            "left_index",
            "left_peace",
            "left_open",
            "left_ok",
            "left_fist",
            "both",
        ):
            if path.name.startswith(pref):
                pose = pref
                break
        bucket = per_pose.setdefault(pose, {"n": 0, "hit": 0, "ms": [], "score": []})
        bucket["n"] += 1
        bucket["ms"].append(ms)
        if hands:
            n_hands += 1
            bucket["hit"] += 1
            scores.append(hands[0]["score"])
            bucket["score"].append(hands[0]["score"])
        else:
            n_empty += 1

    n = len(times)
    mean_ms = sum(times) / n if n else float("nan")
    summary = {
        "name": name,
        "onnx": str(onnx),
        "imgsz": size,
        "n_images": n,
        "detect_rate": (n_hands / n) if n else 0.0,
        "empty": n_empty,
        "score_mean": (sum(scores) / len(scores)) if scores else float("nan"),
        "ms_mean": mean_ms,
        "ms_p50": pct(times, 50),
        "ms_p95": pct(times, 95),
        "fps_est": (1000.0 / mean_ms) if mean_ms > 0 else 0.0,
        "per_pose": {
            k: {
                "n": v["n"],
                "detect_rate": v["hit"] / v["n"] if v["n"] else 0.0,
                "ms_mean": sum(v["ms"]) / len(v["ms"]) if v["ms"] else float("nan"),
                "score_mean": sum(v["score"]) / len(v["score"]) if v["score"] else float("nan"),
            }
            for k, v in sorted(per_pose.items())
        },
    }
    print(
        f"    detect_rate={summary['detect_rate']:.3f}  "
        f"score_mean={summary['score_mean']:.3f}  "
        f"ms_mean={summary['ms_mean']:.1f}  "
        f"p50={summary['ms_p50']:.1f}  p95={summary['ms_p95']:.1f}  "
        f"fps_est≈{summary['fps_est']:.1f}"
    )
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--old",
        default="models/yolo26_hand_pose_416.onnx",
        help="Previous / baseline ONNX (default: stock 416)",
    )
    ap.add_argument(
        "--new",
        default="models/yolo26_hand_pose_416_4k+_data.onnx",
        help="Current / personal ONNX (default: 416_4k+_data)",
    )
    ap.add_argument(
        "--images",
        nargs="+",
        default=["data/personal_hands/raw/images"],
        help="Image files and/or directories",
    )
    ap.add_argument("--limit", type=int, default=300, help="Max images (0=all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument(
        "--device",
        default="cpu",
        choices=("cpu", "cuda", "gpu"),
        help="ORT execution device (cuda/gpu needs onnxruntime-gpu)",
    )
    ap.add_argument("--out", default="probe-out/bench_models.json")
    args = ap.parse_args()

    old_p = Path(args.old)
    new_p = Path(args.new)
    if not old_p.is_file():
        raise SystemExit(f"missing --old {old_p}")
    if not new_p.is_file():
        raise SystemExit(f"missing --new {new_p}")

    images = collect_images(args.images, args.limit, args.seed)
    if not images:
        raise SystemExit("no images found")
    print(f"benchmarking {len(images)} images")
    print(f"  OLD = {old_p}")
    print(f"  NEW = {new_p}")

    device = "cuda" if args.device == "gpu" else args.device
    old_s = bench_one("OLD", old_p, images, args.warmup, args.conf, device)
    new_s = bench_one("NEW", new_p, images, args.warmup, args.conf, device)

    print("\n==> delta (NEW − OLD)")
    if old_s["imgsz"] != new_s["imgsz"]:
        print(
            f"  NOTE: imgsz differs ({old_s['imgsz']} vs {new_s['imgsz']}) — "
            "speed delta is not apples-to-apples"
        )
    d_ms = new_s["ms_mean"] - old_s["ms_mean"]
    d_det = new_s["detect_rate"] - old_s["detect_rate"]
    d_sc = new_s["score_mean"] - old_s["score_mean"]
    print(f"  ms_mean:      {d_ms:+.1f} ms  ({'faster' if d_ms < 0 else 'slower'})")
    print(f"  detect_rate:  {d_det:+.3f}")
    print(f"  score_mean:   {d_sc:+.3f}")

    # per-pose detect_rate where both have samples
    print("\n  per-pose detect_rate (OLD → NEW):")
    poses = sorted(set(old_s["per_pose"]) | set(new_s["per_pose"]))
    for pose in poses:
        o = old_s["per_pose"].get(pose)
        n = new_s["per_pose"].get(pose)
        if not o or not n:
            continue
        print(
            f"    {pose:16s}  {o['detect_rate']:.2f} → {n['detect_rate']:.2f}  "
            f"(n={n['n']}, score {o['score_mean']:.2f}→{n['score_mean']:.2f})"
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"old": old_s, "new": new_s, "images": [str(p) for p in images]}
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
