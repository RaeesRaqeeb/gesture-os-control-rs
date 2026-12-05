# Personal YOLO hand-pose fine-tune (MediaPipe distill)

Goal: teach YOLO **your** hands/camera so `GESTURE_INFER=ort` gets MediaPipe-like
fingertips at YOLO speed. We do **not** fine-tune MediaPipe itself.

## Pipeline

```text
webcam frames  →  MediaPipe pseudo-labels  →  YOLO train  →  ONNX  →  session
```

### 0) One-time deps

```bash
cd /home/raqeeb/gesture-os-control-rs

# MediaPipe (labeling + collect uses OpenCV from this venv or system)
# Lab venv already has mediapipe:
#   /home/raqeeb/Mouse controller/.venv/bin/python

# Ultralytics for train/export
uv venv .venv-yolo
.venv-yolo/bin/python -m pip install -U ultralytics onnx onnxslim opencv-python-headless
./scripts/download_yolo26_hand_pose.sh   # ensures models/checkpoints/yolo26_hand_pose.pt
```

### 1) Collect (~200–500 frames recommended)

Hold each prompted pose; press **SPACE** to save. Cover angles/distances/lighting.

```bash
"/home/raqeeb/Mouse controller/.venv/bin/python" \
  scripts/finetune/collect_hand_frames.py --camera 0
```

Writes `data/personal_hands/raw/images/`.

### 2) Pseudo-label with MediaPipe

```bash
"/home/raqeeb/Mouse controller/.venv/bin/python" \
  scripts/finetune/mp_pseudo_label.py
```

Writes `data/personal_hands/dataset/` + `data/personal_hands/hand_keypoints.yaml`.

### 3) Train + export ONNX

CPU (slow, overnight OK):

```bash
EPOCHS=50 IMGSZ=416 EXPORT_IMGSZ=320 DEVICE=cpu \
  ./scripts/finetune/train_yolo_hand.sh
```

If you have an NVIDIA GPU:

```bash
EPOCHS=80 IMGSZ=416 EXPORT_IMGSZ=320 DEVICE=0 BATCH=16 \
  ./scripts/finetune/train_yolo_hand.sh
```

### 3b) Train on Kaggle GPU (optional)

1. Collect + `mp_pseudo_label.py` on this laptop (needs camera / MediaPipe).
2. Pack upload zip:

```bash
./scripts/finetune/pack_kaggle_dataset.sh
# → personal_hands_kaggle.zip
```

3. Upload that zip as a **Kaggle Dataset**, create a **GPU** notebook, add the dataset as Input.
4. Copy/paste or upload `scripts/finetune/kaggle_train_hand_pose.py` and run all cells.
5. Download `yolo26_hand_pose_personal_416.onnx` (and 320) from `/kaggle/working` into `models/`.

Outputs:

- `models/yolo26_hand_pose_personal_320.onnx`
- `models/yolo26_hand_pose_personal_416.onnx`
- `models/checkpoints/yolo26_hand_pose_personal.pt`

### 4) Run session on the personal model

```bash
. "$HOME/.cargo/env"
export GESTURE_INFER=ort
export GESTURE_MODEL=/home/raqeeb/gesture-os-control-rs/models/yolo26_hand_pose_personal_320.onnx
cargo run -p gesture-os-daemon --bin gesture-os-session --release -- --arm
```

## Tips

- Prefer **many short clips** of pinch / OK / peace over random waving.
- If OK still weak, collect more `left_ok` frames and re-run steps 2–4.
- Start from `models/checkpoints/yolo26_hand_pose.pt` (poptoz hand weights), not raw body pose.
- AGPL applies to Ultralytics YOLO weights — see `models/YOLO26_LICENSE.txt`.
