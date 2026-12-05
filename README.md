# Gesture OS Control (Rust)

Headless Linux gesture control: webcam → hand landmarker → two-hand gestures → `uinput` absolute pointer and system keys. Rust port of the [Mouse-controller](https://github.com/RaeesRaqeeb/Mouse-controller) Gesture OS Control lab (separate repository).

**How to use the gestures:** [`docs/GESTURES.md`](docs/GESTURES.md)

## Crates

| Crate | Role |
|-------|------|
| `gesture-engine` | Gesture FSM, control gate, hand role assigner |
| `gesture-input` | Linux `/dev/uinput` absolute mouse + key combos |
| `gesture-infer` | V4L2 capture + YOLO26/ORT landmarker (default) + MediaPipe worker fallback |
| `gesture-voice` | Wake/sleep phrase parsing (**live microphone deferred**) |
| `gesture-os-daemon` | Binaries: `gesture-os-daemon` (supervisor), `gesture-os-session` (session) |

## Build

```bash
# CPU ORT (default — what the laptop CPU benches use)
cargo build --release -p gesture-os-daemon
cargo test --workspace
```

**NVIDIA GPU (Quadro T2000 / CUDA EP):**

```bash
# Needs CUDA toolkit ≥13.2 + cuDNN ≥9.23 on PATH (sm_75+).
cargo build --release -p gesture-os-daemon --features ort-cuda
```

ONNX Runtime (`ort`) is enabled by default. Without it:

```bash
cargo build -p gesture-os-daemon --no-default-features --features camera
```

## Models

YOLO ONNX exports and train checkpoints are **included under `models/`** (AGPL-3.0 Ultralytics — see `models/YOLO26_LICENSE.txt`).

**Base model (before the 4k+ fine-tune):** a community **YOLO26s-pose hand-keypoint** fine-tune (21 MediaPipe-order points), not stock COCO body-pose.

| Source | Link |
|--------|------|
| GitHub (fine-tuned hand weights) | [vbalab/YOLO26s-pose-hands](https://github.com/vbalab/YOLO26s-pose-hands) |
| Hugging Face (weights used by the download script) | [poptoz/yolo26-hand-pose-face-detection](https://huggingface.co/poptoz/yolo26-hand-pose-face-detection) |

Stock exports here (`yolo26_hand_pose_320.onnx` / `_416.onnx`, `checkpoints/yolo26_hand_pose.pt`) come from that hand-finetuned line. `*_4k+_data` / `best.onnx` continue from it after further fine-tuning on **4k+** labeled gestures.

| File | Role |
|------|------|
| `models/best.onnx` | Preferred live model (416 fine-tune on 4k+ gestures) |
| `models/yolo26_hand_pose_416_4k+_data.onnx` | Fine-tune @416 (quality) |
| `models/yolo26_hand_pose_320_4k+_data.onnx` | Fine-tune @320 (faster on CPU) |
| `models/yolo26_hand_pose_416.onnx` / `_320.onnx` | Stock baseline (from the Hugging Face base above) |
| `models/checkpoints/*.pt` | Ultralytics checkpoints for continued fine-tune |

MediaPipe `.task` is optional (`./scripts/download_model.sh`).  
Re-export / retrain: [`scripts/finetune/README.md`](scripts/finetune/README.md).  
Override path: `export GESTURE_MODEL=models/best.onnx`.

## Run (Linux desktop)

```bash
./scripts/download_yolo26_hand_pose.sh   # once, if no fine-tune export yet

export GESTURE_INFER=ort
# export GESTURE_MODEL=models/best.onnx
# export GESTURE_YOLO_IMGSZ=320
# export GESTURE_PINCH_THRESHOLD=0.28

cargo run -p gesture-os-daemon --bin gesture-os-session --release -- \
  --screen 1920x1080 --camera 0 --arm
```

**Live on Quadro T2000 (CUDA):**

```bash
./scripts/setup_ort_cuda_libs.sh   # once — installs CUDA 13 + cuDNN into .venv-ort-cuda
cargo build --release -p gesture-os-daemon --features ort-cuda
./scripts/run_session_cuda.sh --screen 1920x1080 --camera 0 --arm
```

`run_session_cuda.sh` puts NVIDIA libs on `LD_LIBRARY_PATH` and preloads them.  
Without that, `ort-cuda` **silently falls back to CPU** and `best.onnx` @416 is ~70 ms (~14 FPS) — slower than MediaPipe. With CUDA libs: ~12–15 ms detect (~60–80 FPS theoretical).

**Offline speed (CPU vs GPU, no camera) — Quadro T2000:**

```bash
# First run downloads onnxruntime-gpu[cuda,cudnn] (~1 GB) via uv
./scripts/bench_ort_detect.sh                                    # CPU + CUDA
DEVICE=cuda GESTURE_MODEL=models/best.onnx ./scripts/bench_ort_gpu.sh
```

On this machine @416 `best.onnx`: CPU ~41 ms p50 (~24 FPS) vs CUDA ~12 ms p50 (~84 FPS), inference only.

Needs `/dev/video*` and `/dev/uinput` access for the live session.

On **GNOME Wayland**, absolute uinput mice are often ignored (device shows up as a joystick). The session auto-selects **relative** pointer deltas (`GESTURE_POINTER=rel`). Force absolute only on X11 with `GESTURE_POINTER=abs`.

**Pointer feel** — Dual mode is a **hand-relative trackpad** (palm deltas move the cursor; the pad stays with your hand, not fixed on the camera/screen). Less hand travel:

```bash
export GESTURE_ROI_MARGIN=0.05      # default 0.05; smaller = more cursor per hand move
export GESTURE_POINTER_GAIN=2.0     # default 2.0; higher = more cursor travel per hand move
export GESTURE_PINCH_THRESHOLD=0.14 # tip-touch only (~0); raise to 0.18 if clicks feel hard
```

### Backends

| Backend | Env | Notes |
|---------|-----|--------|
| YOLO26 + ORT | `GESTURE_INFER=ort` | Default (CPU EP unless built with `ort-cuda`) |
| YOLO26 + ORT CUDA | `--features ort-cuda` + `GESTURE_ORT_EP=cuda` | Quadro T2000 / NVIDIA GPU |
| MediaPipe Tasks | `GESTURE_INFER=mediapipe` | Set `GESTURE_MP_PYTHON` to a venv with mediapipe |
| Hybrid | `GESTURE_INFER=hybrid` | YOLO for cursor; MediaPipe for tip-heavy poses |

## Fine-tune

When tip accuracy needs improvement, distill MediaPipe labels into YOLO on **4k+** gesture frames (or more):

→ [`scripts/finetune/README.md`](scripts/finetune/README.md)  
→ Engineering notes: [`docs/HISTORY-yolo26-ort.md`](docs/HISTORY-yolo26-ort.md)

## Debug

```bash
cargo build -p gesture-os-daemon --release --bin gesture-probe
./scripts/debug/run_probe.sh image path/to/hand.jpg --model models/best.onnx
```

→ [`scripts/debug/README.md`](scripts/debug/README.md)

## CI / no camera

```bash
cargo run -p gesture-os-daemon --bin gesture-os-session -- --dry-run --dry-frames 30
```

## Install (systemd user unit)

```bash
./deploy/install.sh
systemctl --user enable --now gesture-os-control.service
```

## License

MIT for this Rust code. Downloaded YOLO26 weights remain AGPL-3.0 unless an Ultralytics Enterprise license applies.
