# Hand landmarker models

Default inference: **YOLO26 hand-pose** via ONNX Runtime. MediaPipe Tasks is an optional Python-worker fallback.

## Shipped weights

| File | Role |
|------|------|
| `best.onnx` / `best_4k+_data.onnx` | Preferred live model (416 fine-tune on **4k+** gesture frames) |
| `yolo26_hand_pose_416_4k+_data.onnx` | Fine-tune @416 |
| `yolo26_hand_pose_320_4k+_data.onnx` | Fine-tune @320 (faster CPU) |
| `yolo26_hand_pose_personal_{320,416}.onnx` | Aliases of the fine-tune exports |
| `yolo26_hand_pose_{320,416}.onnx` | Stock poptoz baseline |
| `yolo26_hand_pose_fp16.onnx` | Stock fp16 @640 |
| `checkpoints/yolo26_hand_pose.pt` | Stock Ultralytics checkpoint |
| `checkpoints/yolo26_hand_pose_personal.pt` | Fine-tune checkpoint (continue training) |

**License:** Ultralytics YOLO26 → **AGPL-3.0** (or Enterprise) — `YOLO26_LICENSE.txt`.

**Base before the 4k+ fine-tune** (community YOLO26s-pose → 21 hand keypoints):

- GitHub: [vbalab/YOLO26s-pose-hands](https://github.com/vbalab/YOLO26s-pose-hands)
- Hugging Face (download script): [poptoz/yolo26-hand-pose-face-detection](https://huggingface.co/poptoz/yolo26-hand-pose-face-detection)

## Format

| Item | Value |
|------|--------|
| Input | `(1, 3, S, S)` NCHW RGB float32 in `[0,1]` — S = 320 / 416 / 640 |
| Output | `(1, 300, 69)` NMS-free: box + conf + 21×`(x,y,vis)` (MediaPipe order) |

## Optional MediaPipe Tasks

```bash
./scripts/download_model.sh   # → hand_landmarker.task (not required for ORT default)
```

## Run

```bash
export GESTURE_INFER=ort
export GESTURE_MODEL=models/best.onnx
cargo run -p gesture-os-daemon --bin gesture-os-session --release -- \
  --screen 1920x1080 --camera 0 --arm
```

Gesture how-to: [`docs/GESTURES.md`](../docs/GESTURES.md).  
Fine-tune more data: [`scripts/finetune/README.md`](../scripts/finetune/README.md).
