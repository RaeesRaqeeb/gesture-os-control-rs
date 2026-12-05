# Hand landmarker models

Production inference defaults to **in-process YOLO26 hand-pose** via ONNX Runtime
(`ort` crate, downloadable ORT binaries). MediaPipe Tasks `.task` remains an
optional Python-worker fallback.

## YOLO26 hand pose (default)

| Item | Choice |
|------|--------|
| Source | [poptoz/yolo26-hand-pose-face-detection](https://huggingface.co/poptoz/yolo26-hand-pose-face-detection) `yolo26_hand_pose` |
| Format | ONNX (FP16 recommended; FP32 also available) |
| Input | `(1, 3, 640, 640)` NCHW RGB float32, 0..1 (letterboxed) |
| Output | `(1, 300, 69)` NMS-free: `xyxy, conf, class, 21×(x,y,vis)` MediaPipe order |
| Runtime | ONNX Runtime via `ort` (`download-binaries`) |
| License | **AGPL-3.0** (Ultralytics YOLO26 base) or Ultralytics Enterprise — see `YOLO26_LICENSE.txt` |

Smaller imgsz (320/416) is not published for this export; the session letterboxes
camera frames to the model’s fixed 640. Override only if you re-export:
`GESTURE_YOLO_IMGSZ` (must match the ONNX graph).

### Download

```bash
# From repo root
./scripts/download_yolo26_hand_pose.sh
# optional: YOLO26_VARIANT=fp32 ./scripts/download_yolo26_hand_pose.sh
```

Writes `models/yolo26_hand_pose_fp16.onnx` (gitignored) + `models/YOLO26_LICENSE.txt`.

### Run (ORT default)

```bash
cd /home/raqeeb/gesture-os-control-rs
. "$HOME/.cargo/env"
./scripts/download_yolo26_hand_pose.sh   # once

cargo run -p gesture-os-daemon --bin gesture-os-session --release -- \
  --screen 1920x1080 --camera 0 --arm
```

Switch backends:

```bash
export GESTURE_INFER=ort          # default — YOLO26 + ort
export GESTURE_INFER=mediapipe    # Python MediaPipe Tasks worker
export GESTURE_MODEL=models/yolo26_hand_pose_fp16.onnx   # optional override
```

## MediaPipe Tasks (fallback)

```bash
./scripts/download_model.sh   # hand_landmarker.task
export GESTURE_INFER=mediapipe
export GESTURE_MP_PYTHON="/home/raqeeb/Mouse controller/.venv/bin/python"
cargo run -p gesture-os-daemon --bin gesture-os-session --release -- --arm
```

## Legacy conversion notes

The older MediaPipe→ONNX conversion path (`download_model.sh` + TFLite extract)
is retained for experimentation; the live default no longer depends on it.

Without a camera / for CI, use **`--dry-run`** (mock landmarks; no device or model blob).
