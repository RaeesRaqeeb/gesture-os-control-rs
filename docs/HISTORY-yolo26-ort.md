# YOLO26 / ORT development history

Engineering notes for the YOLO26 ONNX Runtime landmarker path: why it was added, what was measured, and what followed. For **how to use gestures**, see [`GESTURES.md`](GESTURES.md).

## Summary

| Topic | Outcome |
|-------|---------|
| Default landmarker | YOLO26s-pose ONNX via in-process ORT (`GESTURE_INFER=ort`) |
| MediaPipe | Optional fallback / hybrid teacher for fine-tune labels |
| Fine-tune | Distill on **4k+ labeled gesture frames** when tip accuracy needs it |
| Weights in git | YOLO ONNX + checkpoints under `models/` (AGPL); see `models/README.md` |

## Latency (CPU ORT, typical laptop)

| Export size | Approx. detect time | Approx. live FPS |
|-------------|---------------------|------------------|
| 640 | ~145–165 ms | ~5–7 |
| 416 | ~40–65 ms | ~15–18 |
| 320 | ~35–50 ms | ~18–22 |

Camera grab is ~2 ms; almost all frame time is ORT inference. Fine-tuning improves landmark quality; it does not replace ORT with a faster architecture.

## Latency (GPU ORT — Quadro T2000)

Measured offline (`models/best.onnx` @416, inference only, Quadro T2000 / sm_75):

| Device | p50 detect | Theoretical max FPS |
|--------|------------|---------------------|
| CPU ORT | ~41 ms | ~24 |
| CUDA ORT | ~12 ms | ~84 |

```bash
cargo build --release -p gesture-os-daemon --features ort-cuda
DEVICE=cuda GESTURE_MODEL=models/best.onnx ./scripts/bench_ort_gpu.sh
# or CPU+GPU compare:
GESTURE_MODEL=models/best.onnx ./scripts/bench_ort_detect.sh
```

Python microbench pulls `onnxruntime-gpu[cuda,cudnn]` via `uv` and calls `preload_dlls()`.

Rust `ort-cuda` needs the same CUDA 13 + cuDNN 9 **shared libs** on the loader path. Without them the CUDA EP registers as preferred but **falls back to CPU** (~70 ms @416 / ~14 FPS — slower than MediaPipe). Fix:

```bash
./scripts/setup_ort_cuda_libs.sh
./scripts/run_session_cuda.sh --screen 1920x1080 --camera 0 --arm
```

## Fine-tune (4k+ gestures)

When stock tips are weak, MediaPipe labels are distilled into YOLO (`scripts/finetune/`).  
A large run used **4k+** labeled frames; exports are named like `yolo26_hand_pose_416_4k+_data.onnx`. Prefer that (or `best.onnx`) over stock for live use.

Stills A/B @416 (stock vs fine-tune): similar ORT ms; higher detect rate / confidence on the fine-tuned export.

## Wayland pointer (GNOME)

Absolute `ABS_X`/`ABS_Y` uinput with `resolution=100` was advertised by udev as a ~19×10 mm tablet (`ID_INPUT_WIDTH_MM`), so GNOME Wayland did not move the desktop cursor even though live ticks showed `mouse=1` / `ms_uinput>0`.

Fix: default to **relative** `REL_X`/`REL_Y` deltas on Wayland (`GESTURE_POINTER=rel`, auto-detected). Absolute mode keeps realistic mm resolution for X11.

## Gesture UX notes (engine)

| Change | Reason |
|--------|--------|
| Pinch / OK require near tip-touch | Avoid firing while fingers are still approaching |
| Open palm → app switcher only | Volume-on-palm fought OK / app-switch |
| Index-only → tab swipe | Point + swipe tip for Ctrl+Tab family shortcuts |

Full gesture table: [`GESTURES.md`](GESTURES.md).  
Train pipeline: [`scripts/finetune/README.md`](../scripts/finetune/README.md).
