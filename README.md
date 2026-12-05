# Gesture OS Control (Rust)

Headless Linux gesture control: webcam → hand landmarker → two-hand gestures → `uinput` absolute pointer and system keys. Rust port of the [Mouse-controller](https://github.com/RaeesRaqeeb/Mouse-controller) Gesture OS Control lab (separate repository).

**How to use the gestures:** [`docs/GESTURES.md`](docs/GESTURES.md)

## Crates

| Crate | Role |
|-------|------|
| `gesture-engine` | Gesture FSM, control gate, hand role assigner |
| `gesture-input` | Linux `/dev/uinput` absolute mouse + key combos |
| `gesture-infer` | V4L2 capture + YOLO26/ORT landmarker (default) + MediaPipe worker fallback |
| `gesture-voice` | Wake/sleep phrases + live Vosk mic worker (`wake up buddy` / `sleep buddy`) |
| `gesture-os-daemon` | Binaries: `gesture-os-daemon` (supervisor), `gesture-os-session` (session) |

## Build

```bash
# CPU ORT (default)
cargo build --release -p gesture-os-daemon
cargo test --workspace
```

**NVIDIA GPU build (Quadro T2000 / CUDA EP, sm_75+):**

```bash
# One-time: CUDA 13 + cuDNN dylibs for ORT (avoids silent CPU fallback)
./scripts/setup_ort_cuda_libs.sh

# Release binary with ORT CUDA execution provider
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

One-time setup (model + optional CUDA libs):

```bash
./scripts/download_yolo26_hand_pose.sh   # if models/best.onnx missing
./scripts/setup_ort_cuda_libs.sh         # only needed for GPU
./deploy/install.sh                      # builds + Desktop icons
```

### Click to run (recommended)

After `./deploy/install.sh`, double-click on the Desktop (Ctrl+C stops):

| Icon | Script | Backend |
|------|--------|---------|
| **Gesture OS (CUDA)** | `./scripts/launch_session_cuda.sh` | GPU ORT |
| **Gesture OS (CPU)** | `./scripts/launch_session_cpu.sh` | CPU ORT |

If GNOME asks, choose **Allow Launching**.

### Shell commands

**CUDA (Quadro T2000 / GPU):**

```bash
./scripts/setup_ort_cuda_libs.sh   # once
cargo build --release -p gesture-os-daemon --features ort-cuda
./scripts/run_session_cuda.sh --screen 1920x1080 --camera 0 --arm
# or click-style wrapper:
./scripts/launch_session_cuda.sh
```

`run_session_cuda.sh` preloads CUDA/cuDNN. Without that, `ort-cuda` can **silently fall back to CPU**.

**CPU only:**

```bash
cargo build --release -p gesture-os-daemon
./scripts/run_session_cpu.sh --screen 1920x1080 --camera 0 --arm
# or click-style wrapper:
./scripts/launch_session_cpu.sh
```

Equivalent one-liner:

```bash
GESTURE_INFER=ort GESTURE_ORT_EP=cpu GESTURE_MODEL=models/best.onnx \
  ./target/release/gesture-os-session --screen 1920x1080 --camera 0 --arm
```

**Offline bench (CPU vs GPU, no camera):**

```bash
./scripts/bench_ort_detect.sh
# or GPU-only:
DEVICE=cuda GESTURE_MODEL=models/best.onnx ./scripts/bench_ort_gpu.sh
```

### GPU results (Precision 5540 · Quadro T2000 · `models/best.onnx` @416)

Measured 2026-12-05 (Asia/Karachi) with `./scripts/bench_ort_detect.sh` and live `./scripts/run_session_cuda.sh`.

| Path | Providers | p50 | p90 | mean | Theoretical max FPS (infer only) |
|------|-----------|-----|-----|------|----------------------------------|
| CPU ORT | `CPUExecutionProvider` | 36.5 ms | 54.6 ms | 40.9 ms | ≈27.4 |
| CUDA ORT | `CUDAExecutionProvider` (+ CPU fallback listed) | 11.6 ms | 13.6 ms | 11.8 ms | ≈86.5 |

**Live session (CUDA, armed):** after first-frame CUDA warmup (~900 ms once), steady `ort_run_ms≈14–15` and end-to-end ~15–30 FPS (camera / grab limited, not ORT). Look for log lines `prefer_cuda=true` and `preloaded CUDA/cuDNN dylibs`.

## Performance (what actually made it faster)

Most of the speed win is **YOLO + smaller input size + CUDA ORT**, not “Rust vs Python” as a language. Fine-tuning on **4k+** frames mainly improved **gesture quality / detect rate**, not FPS. Rust’s role here is production plumbing (daemon, voice, Wayland `uinput`) and **in-process ONNX** without a Python landmarker subprocess.

Baseline for comparison: the Python lab ([Mouse-controller](https://github.com/RaeesRaqeeb/Mouse-controller)) with MediaPipe Hands / Streamlit (~10–15 FPS on this laptop when the landmarker is the bottleneck).

| Change | What it fixed | Rough effect (Precision 5540 / Quadro T2000) |
|--------|---------------|-----------------------------------------------|
| Rust shell (V4L2, engine, uinput) | Dropped Streamlit/UI; cleaner loop | Small overhead win; gesture math ~0 ms |
| MediaPipe still via Python worker | Same TFLite CPU path | No real FPS gain (~10–15) |
| YOLO26 + `ort` in-process | No Python IPC | Big when paired with imgsz/EP |
| imgsz 640 → 416/320 | Less compute | ~6 FPS → ~15–18 FPS (CPU) |
| Fine-tune 4k+ frames | Better tips/detect | Quality up; FPS ≈ same architecture |
| CUDA ORT (T2000) | Real GPU EP | ~40 ms CPU → ~12–15 ms GPU (~30 FPS live) |

Offline ORT microbench (`best.onnx` @416): CPU p50 **36.5 ms** vs CUDA p50 **11.6 ms** (see table above).

### Desktop launchers (no voice)

`./deploy/install.sh` places **Gesture OS (CUDA)** and **Gesture OS (CPU)** on the Desktop. Always-on mic/voice is **not** enabled. Needs `/dev/video*` and `/dev/uinput`.

### Voice daemon (optional / opt-in)

Mic wake/sleep is optional — detection is weak on short Vosk. Prefer the desktop icon above.

```bash
./scripts/setup_vosk_voice.sh
./scripts/run_daemon_cuda.sh
# or: systemctl --user enable --now gesture-os-control.service
```

To stop a previously enabled voice service:

```bash
systemctl --user stop gesture-os-control.service
systemctl --user disable gesture-os-control.service
```

On **GNOME Wayland**, absolute uinput mice are often ignored (device shows up as a joystick). The session auto-selects **relative** pointer deltas (`GESTURE_POINTER=rel`). Force absolute only on X11 with `GESTURE_POINTER=abs`.

**Pointer feel** — absolute palm→screen (pre-GPU Dual defaults). Override if needed:

```bash
export GESTURE_ROI_MARGIN=0.28      # default 0.28; smaller = less hand travel / more reach
export GESTURE_POINTER_GAIN=1.0     # default 1.0 (linear); raise for more cursor per hand move
export GESTURE_PINCH_THRESHOLD=0.28 # default 0.28; lower = stricter tip-touch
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

## Install (desktop icons)

```bash
./deploy/install.sh
# Double-click “Gesture OS (CUDA)” or “Gesture OS (CPU)” (Ctrl+C to stop)
```

## License

MIT for this Rust code. Downloaded YOLO26 weights remain AGPL-3.0 unless an Ultralytics Enterprise license applies.
