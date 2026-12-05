# Hand landmarker models

**Git contains documentation and license text only.**  
Binary weights (`.onnx`, `.pt`, `.task`, `.tflite`) are **gitignored** — download or fine-tune them locally.

Default inference: **YOLO26 hand-pose** via ONNX Runtime. MediaPipe Tasks is an optional Python-worker fallback.

## Why weights are not in the repo

| Reason | Detail |
|--------|--------|
| Size | Each ONNX is ~20–40 MB |
| License | Ultralytics YOLO26 → **AGPL-3.0** (or Enterprise); keep redistribution explicit |
| Fine-tunes | Exports are environment-specific; regenerate with the finetune pipeline |

## YOLO26 hand pose

| Item | Choice |
|------|--------|
| Stock source | [poptoz/yolo26-hand-pose-face-detection](https://huggingface.co/poptoz/yolo26-hand-pose-face-detection) (YOLO26**s**-pose, MediaPipe keypoint order) |
| Format | ONNX, NMS-free |
| Input | `(1, 3, S, S)` NCHW RGB float32 in `[0,1]` — **S = 320 / 416 / 640** |
| Output | `(1, 300, 69)` → box + conf + 21×`(x,y,vis)` |
| Runtime | ONNX Runtime (`ort` crate) |
| License | AGPL-3.0 — `YOLO26_LICENSE.txt` |

There is no public YOLO26**n**-hand ONNX; stock `yolo26n-pose` is COCO **body** pose.

### Stock download

```bash
./scripts/download_yolo26_hand_pose.sh
# optional: YOLO26_IMGSZ=416 ./scripts/download_yolo26_hand_pose.sh
```

### Fine-tune (4k+ gestures)

When tip accuracy needs work, distill MediaPipe → YOLO on **4k+** labeled gesture frames (or more). See [`scripts/finetune/README.md`](../scripts/finetune/README.md).

| File | Meaning |
|------|---------|
| `yolo26_hand_pose_416_4k+_data.onnx` | Fine-tune @416 (quality) |
| `yolo26_hand_pose_320_4k+_data.onnx` | Fine-tune @320 (faster CPU) |
| `best.onnx` / `best_4k+_data.onnx` | Convenience copy of the preferred 416 export |

`gesture-os-session` prefers these over stock when present:

```bash
export GESTURE_MODEL=models/yolo26_hand_pose_416_4k+_data.onnx
```

### Run

```bash
export GESTURE_INFER=ort
cargo run -p gesture-os-daemon --bin gesture-os-session --release -- \
  --screen 1920x1080 --camera 0 --arm
```

## MediaPipe Tasks (fallback)

```bash
./scripts/download_model.sh
export GESTURE_INFER=mediapipe
export GESTURE_MP_PYTHON="/path/to/venv/with/mediapipe/bin/python"
cargo run -p gesture-os-daemon --bin gesture-os-session --release -- --arm
```

Gesture how-to: [`docs/GESTURES.md`](../docs/GESTURES.md).
