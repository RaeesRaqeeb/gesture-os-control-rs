# YOLO hand-pose fine-tune

Improve tip accuracy by distilling **MediaPipe labels → YOLO** on a large gesture set (**4k+** frames when tip quality needs it). MediaPipe is a teacher only; it is not fine-tuned.

Shipped baselines and the 4k+ fine-tune live under `models/`. After a new export, replace `best.onnx` / `*_4k+_data.onnx` as needed.

## Layout (append-safe)

```text
data/personal_hands/
  raw/images/          # all captures (APPEND ONLY — pipeline never deletes these)
  dataset/             # rebuilt from ALL raw on each `label` run
  hand_keypoints.yaml
models/checkpoints/
  yolo26_hand_pose.pt             # stock base (from download script)
  yolo26_hand_pose_personal.pt    # continued fine-tune checkpoint
models/
  yolo26_hand_pose_416_4k+_data.onnx   # fine-tune @416 after 4k+ gestures
  yolo26_hand_pose_320_4k+_data.onnx   # same distill @320
  best.onnx                            # copy of the preferred 416 export
```

`collect` only adds JPEGs. `label` rebuilds `dataset/` from the full `raw/` tree.

## Driver

```bash
./scripts/finetune/pipeline.sh status
```

### 1) Collect frames

Focus weak poses (e.g. right-click = index tip up + thumb–middle, pinch, release, left OK, open palm, left index-point):

```bash
./scripts/finetune/pipeline.sh collect
# SPACE=save  n=next pose  q=quit
# Aim for dozens of clean frames per weak pose
```

### 2) Pseudo-label (old + new)

```bash
./scripts/finetune/pipeline.sh label
```

Uses MediaPipe from `MP_PY` (override to any venv with `mediapipe` + OpenCV). Previous `dataset/` is backed up first.

### 3a) Train locally (NVIDIA GPU)

```bash
./scripts/finetune/pipeline.sh train
# or after collect: ./scripts/finetune/pipeline.sh all-local
```

Defaults: `DEVICE=0`, `EPOCHS=80`, `IMGSZ=416`, continues from `yolo26_hand_pose_personal.pt` when present.

```bash
EPOCHS=100 BATCH=4 CONTINUE=1 ./scripts/finetune/pipeline.sh train
CONTINUE=0 ./scripts/finetune/pipeline.sh train   # restart from stock base
```

### 3b) Train on Kaggle (or other cloud GPU)

```bash
./scripts/finetune/pipeline.sh pack
# → personal_hands_kaggle.zip  (dataset + base.pt + personal.pt if present)
```

1. Upload the zip as a Kaggle Dataset  
2. GPU notebook → Add data  
3. Run `scripts/finetune/kaggle_train_hand_pose.py`  
4. Download exports and name them for the 4k+ fine-tune:

```bash
cp ~/Downloads/yolo26_hand_pose_personal_416.onnx \
   models/yolo26_hand_pose_416_4k+_data.onnx
cp models/yolo26_hand_pose_416_4k+_data.onnx models/best.onnx
cp models/yolo26_hand_pose_416_4k+_data.onnx models/best_4k+_data.onnx
```

```bash
./scripts/finetune/pipeline.sh all-kaggle   # label + pack
```

### 4) Test live

```bash
export GESTURE_INFER=ort
export GESTURE_MODEL=models/best.onnx   # or models/yolo26_hand_pose_416_4k+_data.onnx
cargo run -p gesture-os-daemon --bin gesture-os-session --release -- \
  --screen 1920x1080 --camera 0 --arm
```

Probe stills:

```bash
./scripts/debug/run_probe.sh image \
  data/personal_hands/raw/images/right_middle_*.jpg \
  --model models/best.onnx --out-dir probe-out/after-train
```

## Laptop GPU vs Kaggle

| Situation | Command |
|-----------|---------|
| Local NVIDIA GPU available | `pipeline.sh train` / `all-local` |
| No GPU / want a larger cloud GPU | `pipeline.sh pack` → Kaggle (or similar) |

CPU training is blocked unless `FORCE_CPU=1` (very slow).

## Dependencies (one-time)

```bash
# Labeling: Python with mediapipe + opencv
export MP_PY=/path/to/venv/bin/python

# Train / export
uv venv .venv-yolo
.venv-yolo/bin/python -m pip install -U ultralytics onnx onnxslim opencv-python-headless
./scripts/download_yolo26_hand_pose.sh
```

AGPL applies to Ultralytics YOLO weights — see `models/YOLO26_LICENSE.txt`.
