# Layered debug probes (model / engine / OS)

Split Gesture OS Control into three layers so you can see **where** quality or lag comes from.

| Layer | What | Tool |
|-------|------|------|
| **A – Model** | 21 landmarks + detect ms | `gesture-probe image`, `compare_mp_yolo.py` |
| **B – Engine** | pose math (ok/pinch/…) + engine ms | same `image` command + `engine-synthetic` |
| **C – OS** | uinput inject ms | `gesture-probe smoke-uinput` |

Live ticks already print `ms_grab / ms_detect / ms_engine / ms_uinput`. These tools isolate each stage offline.

## 0) Build

```bash
cd /home/raqeeb/gesture-os-control-rs
. "$HOME/.cargo/env"
cargo build -p gesture-os-daemon --release --bin gesture-probe
```

## 1) Still images → landmarks + poses (A+B)

Pick “perfect” photos of OK / pinch / open palm / index-point:

```bash
./scripts/debug/run_probe.sh image \
  data/personal_hands/raw/images/left_ok_*.jpg \
  --model models/best.onnx \
  --out-dir probe-out/yolo
```

For each image you get:
- `*_overlay.png` — skeleton drawn on the photo  
- console line with `left_pose` / `right_pose`, `ms_detect`, `ms_engine`  
- `probe-out/.../summary.json`

**Read it:** if tips look wrong on a clear photo → collect more + retrain.  
If tips look good but `left_pose` is wrong → engine thresholds.  
`ms_engine` should be ≪ `ms_detect` (usually &lt;1 ms).

## 2) MediaPipe vs YOLO side-by-side (A)

```bash
# onnxruntime: .venv-yolo ; mediapipe: Mouse-controller venv — or one venv with both
.venv-yolo/bin/python -m pip install -q mediapipe opencv-python-headless  # if needed
.venv-yolo/bin/python scripts/debug/compare_mp_yolo.py \
  --yolo models/best.onnx \
  --mp-task models/hand_landmarker.task \
  --images data/personal_hands/raw/images/left_ok_20261205_163016_00014.jpg \
  --out-dir probe-out/compare
```

YOLO-only (no MediaPipe): add `--no-mp`.

## 2b) Old ONNX vs new ONNX (speed + detect)

Same stills through both models — mean/p50/p95 ORT ms, detect rate, score:

```bash
# Fair @416: stock baseline vs latest personal (best.onnx)
./scripts/debug/bench_models.sh \
  models/yolo26_hand_pose_416.onnx \
  models/best.onnx

# Or previous personal@320 vs new@416 (speed not apples-to-apples)
./scripts/debug/bench_models.sh \
  models/yolo26_hand_pose_personal_320.onnx \
  models/best.onnx
```

JSON report: `probe-out/bench_models.json`.  
Note: copying a new train over `best.onnx` overwrites the previous personal 416 — keep a dated copy next time (`models/best_YYYYMMDD.onnx`).

## 3) Engine only, no model (B)

```bash
./target/release/gesture-probe engine-synthetic --frames 200
```

Times pure Rust classify/route with a synthetic open right hand (mock input).

## 4) OS / uinput only (C)

```bash
# mouse only
./target/release/gesture-probe smoke-uinput --screen 1920x1080

# include launcher / app-switch keys (will affect the desktop)
./target/release/gesture-probe smoke-uinput --screen 1920x1080 --system
```

If this is slow or fails, fix `/dev/uinput` permissions — not the model.

## Suggested loop

1. `compare_mp_yolo.py` on failing gestures → tip quality  
2. `gesture-probe image` → pose labels + `ms_detect` vs `ms_engine`  
3. `smoke-uinput` → confirm OS path  
4. Retrain only when still images show bad landmarks  
