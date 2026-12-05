# Hand landmarker models

Production inference defaults to **in-process YOLO26 hand-pose** via ONNX Runtime
(`ort` crate, downloadable ORT binaries). MediaPipe Tasks `.task` remains an
optional Python-worker fallback.

## YOLO26 hand pose (default)

| Item | Choice |
|------|--------|
| Source | [poptoz/yolo26-hand-pose-face-detection](https://huggingface.co/poptoz/yolo26-hand-pose-face-detection) hand-finetuned YOLO26**s**-pose |
| Format | ONNX (NMS-free); default live **imgsz=416** (fingertips); set `GESTURE_YOLO_IMGSZ=320` for max FPS |
| Input | `(1, 3, S, S)` NCHW RGB float32, 0..1 — S is **320** (default), 416, or 640 |
| Output | `(1, 300, 69)` NMS-free: `xyxy, conf, class, 21×(x,y,vis)` MediaPipe order |
| Runtime | ONNX Runtime via `ort` (`download-binaries`) |
| License | **AGPL-3.0** (Ultralytics YOLO26 base) or Ultralytics Enterprise — see `YOLO26_LICENSE.txt` |

There is **no public YOLO26n-hand** ONNX; stock `yolo26n-pose` is COCO **body** (17 points).  
We keep the hand-finetuned **s** weights and export a **smaller input** (320) for speed.

**Personal distill:** collect your hands → MediaPipe labels → fine-tune →  
`models/yolo26_hand_pose_personal_*.onnx` — see `scripts/finetune/README.md`.

### Download / export

```bash
# From repo root (needs .venv-yolo with ultralytics for 320 export)
./scripts/download_yolo26_hand_pose.sh
# optional: YOLO26_IMGSZ=416 ./scripts/download_yolo26_hand_pose.sh
```

Writes `models/yolo26_hand_pose_320.onnx` (preferred), optional fp16-640 baseline, + `YOLO26_LICENSE.txt`.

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
