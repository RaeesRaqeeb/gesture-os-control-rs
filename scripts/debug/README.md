# Layered debug probes (model / engine / OS)

Isolate whether a gesture failure comes from landmarks, pose math, or OS inject.

| Layer | What | Tool |
|-------|------|------|
| **A – Model** | 21 landmarks + detect ms | `gesture-probe image`, `compare_mp_yolo.py` |
| **B – Engine** | Pose labels (ok / pinch / …) + engine ms | same `image` command + `engine-synthetic` |
| **C – OS** | uinput inject ms | `gesture-probe smoke-uinput` |

Live sessions already print `ms_grab / ms_detect / ms_engine / ms_uinput`.

## Build

```bash
cargo build -p gesture-os-daemon --release --bin gesture-probe
# or: ./scripts/debug/run_probe.sh …  (builds if needed)
```

## 1) Still images → landmarks + poses (A+B)

```bash
./scripts/debug/run_probe.sh image \
  data/personal_hands/raw/images/left_ok_*.jpg \
  --model models/best.onnx \
  --out-dir probe-out/yolo
```

Per image:

- `*_overlay.png` — skeleton overlay  
- console: `left_pose` / `right_pose`, `ms_detect`, `ms_engine`  
- `summary.json` under the out dir  

Interpretation: bad tips on a clear photo → more data / retrain. Good tips but wrong pose → engine thresholds. `ms_engine` should be ≪ `ms_detect`.

## 2) MediaPipe vs YOLO (A)

```bash
# Needs onnxruntime (+ mediapipe unless --no-mp)
.venv-yolo/bin/python scripts/debug/compare_mp_yolo.py \
  --yolo models/best.onnx \
  --mp-task models/hand_landmarker.task \
  --images path/to/frame.jpg \
  --out-dir probe-out/compare
```

YOLO-only: add `--no-mp`.

## 2b) Old ONNX vs new ONNX

Same stills through two models — detect rate, score, ORT ms:

```bash
./scripts/debug/bench_models.sh \
  models/yolo26_hand_pose_416.onnx \
  models/yolo26_hand_pose_416_4k+_data.onnx
```

Report: `probe-out/bench_models_cpu.json` (or `_cuda` when `DEVICE=cuda`).  
Keep dated copies when replacing `best.onnx` so A/B remains possible.

GPU A/B (Quadro T2000 — needs `onnxruntime-gpu` in the venv, or use the uv microbench):

```bash
DEVICE=cuda ./scripts/debug/bench_models.sh
# or inference-only:
./scripts/bench_ort_gpu.sh
```

## 3) Engine only (B)

```bash
./target/release/gesture-probe engine-synthetic --frames 200
```

## 4) OS / uinput only (C)

```bash
./target/release/gesture-probe smoke-uinput --screen 1920x1080
./target/release/gesture-probe smoke-uinput --screen 1920x1080 --system
```

Failures here are device permissions, not the landmarker.

## Suggested loop

1. `compare_mp_yolo.py` on failing gestures → tip quality  
2. `gesture-probe image` → pose labels + timing  
3. `smoke-uinput` → confirm OS path  
4. Retrain only when stills show bad landmarks  
