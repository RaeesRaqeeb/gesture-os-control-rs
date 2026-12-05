# Hand landmarker models

**This folder in git contains documentation and license text only.**  
Binary weights (`.onnx`, `.pt`, `.task`, `.tflite`) are **gitignored** and must be downloaded or trained locally. They are never required in the GitHub tree.

Production inference defaults to **in-process YOLO26 hand-pose** via ONNX Runtime (`ort`). MediaPipe Tasks remains an optional Python-worker fallback.

## Why weights are not in the repo

| Reason | Detail |
|--------|--------|
| Size | Each ONNX is ~20–40 MB; personal checkpoints add more |
| License | Ultralytics YOLO26 → **AGPL-3.0** (or Enterprise); keep redistribution explicit |
| Personal data | Fine-tunes encode a specific camera/hands; not a generic “upstream” asset |

## YOLO26 hand pose (default)

| Item | Choice |
|------|--------|
| Stock source | [poptoz/yolo26-hand-pose-face-detection](https://huggingface.co/poptoz/yolo26-hand-pose-face-detection) (YOLO26**s**-pose, MediaPipe keypoint order) |
| Format | ONNX, NMS-free |
| Input | `(1, 3, S, S)` NCHW RGB float32 in `[0,1]` — **S = 320 / 416 / 640** |
| Output | `(1, 300, 69)` → box + conf + 21×`(x,y,vis)` |
| Runtime | ONNX Runtime via the `ort` crate |
| License | AGPL-3.0 — see `YOLO26_LICENSE.txt` |

There is no public YOLO26**n**-hand ONNX; stock `yolo26n-pose` is COCO **body** pose.

### Obtain stock weights

```bash
./scripts/download_yolo26_hand_pose.sh
# optional: YOLO26_IMGSZ=416 ./scripts/download_yolo26_hand_pose.sh
```

Writes under `models/` (local only), e.g. `yolo26_hand_pose_320.onnx`.

### Personal fine-tune (recommended)

Pipeline: capture → MediaPipe pseudo-labels → Ultralytics train → export ONNX.  
See [`scripts/finetune/README.md`](../scripts/finetune/README.md).

After training on a large personal set (~4k+ frames), use names like:

| File | Meaning |
|------|---------|
| `yolo26_hand_pose_416_4k+_data.onnx` | Personal distill @416 (quality default) |
| `yolo26_hand_pose_320_4k+_data.onnx` | Same distill @320 (faster on CPU) |
| `best.onnx` / `best_4k+_data.onnx` | Convenience copy of the preferred 416 export |
| `yolo26_hand_pose_personal_{320,416}.onnx` | Stable aliases used by scripts |

`gesture-os-session` prefers personal / `best*.onnx` over stock when those files exist. Override anytime:

```bash
export GESTURE_MODEL=models/yolo26_hand_pose_416_4k+_data.onnx
```

### Run with ORT

```bash
export GESTURE_INFER=ort
cargo run -p gesture-os-daemon --bin gesture-os-session --release -- \
  --screen 1920x1080 --camera 0 --arm
```

## MediaPipe Tasks (fallback)

```bash
./scripts/download_model.sh   # → models/hand_landmarker.task (local)
export GESTURE_INFER=mediapipe
export GESTURE_MP_PYTHON="/path/to/venv/with/mediapipe/bin/python"
cargo run -p gesture-os-daemon --bin gesture-os-session --release -- --arm
```

## Legacy notes

Older MediaPipe→ONNX conversion notes live in `CONVERSION_TODO.txt`. The live default path does not depend on that conversion.

For CI without devices or weights, use `--dry-run` (mock landmarks).
