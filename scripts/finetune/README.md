# Personal YOLO hand-pose fine-tune pipeline

Teach YOLO **your** hands/camera. MediaPipe only writes labels; we do **not** fine-tune MediaPipe.

## Data layout (append-safe)

```text
data/personal_hands/
  raw/images/          ← all captures (APPEND ONLY — never deleted by pipeline)
  dataset/             ← rebuilt from ALL raw on each `label` run
  hand_keypoints.yaml
models/checkpoints/
  yolo26_hand_pose.pt            ← base
  yolo26_hand_pose_personal.pt   ← your fine-tune (continued each round)
models/
  yolo26_hand_pose_personal_416.onnx
  best.onnx                      ← copy of latest 416 for easy testing
```

`collect` only **adds** JPEGs. `label` rebuilds `dataset/` from the full `raw/` tree (old + new).

## One-command driver

```bash
cd /home/raqeeb/gesture-os-control-rs
./scripts/finetune/pipeline.sh status
```

### 1) Collect more frames (keep old ones)

Focus: clean **right-click** (index tip UP, thumb+middle), pinch, pinch-release, left OK, open palm, left index.

```bash
./scripts/finetune/pipeline.sh collect
# SPACE=save  n=next pose  q=quit
# Aim: ≥40–80 new frames per weak pose (right_middle, right_release, left_index, …)
```

### 2) Pseudo-label everything (old + new)

```bash
./scripts/finetune/pipeline.sh label
```

Uses MediaPipe from `MP_PY` (default: Mouse-controller venv). Backs up previous `dataset/` first.

### 3a) Train on this laptop (you have Quadro T2000)

```bash
./scripts/finetune/pipeline.sh train
# or: ./scripts/finetune/pipeline.sh all-local   # label + train
```

Defaults: `DEVICE=0`, `EPOCHS=80`, `IMGSZ=416`, continues from `yolo26_hand_pose_personal.pt` when present.

Overrides:

```bash
EPOCHS=100 BATCH=4 CONTINUE=1 ./scripts/finetune/pipeline.sh train
CONTINUE=0 ./scripts/finetune/pipeline.sh train   # restart from base poptoz weights
```

### 3b) Or train on Kaggle GPU

```bash
./scripts/finetune/pipeline.sh pack
# → personal_hands_kaggle.zip  (dataset + base.pt + personal.pt)
```

1. Upload zip as a Kaggle Dataset  
2. GPU notebook + Add data  
3. Run `scripts/finetune/kaggle_train_hand_pose.py`  
4. Download `yolo26_hand_pose_personal_416.onnx` → `models/` (and copy to `best.onnx`)

```bash
./scripts/finetune/pipeline.sh all-kaggle   # label + pack
```

### 4) Test live

```bash
. "$HOME/.cargo/env"
export GESTURE_INFER=ort
export GESTURE_MODEL=models/best.onnx
cargo run -p gesture-os-daemon --bin gesture-os-session --release -- \
  --screen 1920x1080 --camera 0 --arm
```

Probe stills after train:

```bash
./scripts/debug/run_probe.sh image \
  data/personal_hands/raw/images/right_middle_*.jpg \
  --model models/best.onnx --out-dir probe-out/after-train
```

## Decision: laptop vs Kaggle

| Machine | Command |
|---------|---------|
| NVIDIA GPU present (this laptop: Quadro T2000) | `pipeline.sh train` / `all-local` |
| No GPU / want faster A100/T4 | `pipeline.sh pack` → Kaggle |

CPU train is blocked unless `FORCE_CPU=1` (very slow).

## Deps (one-time)

```bash
# Capture + MediaPipe labels
#   /home/raqeeb/Mouse controller/.venv  (mediapipe + opencv)

# Train/export
uv venv .venv-yolo
.venv-yolo/bin/python -m ensurepip --upgrade   # if pip missing
.venv-yolo/bin/python -m pip install -U ultralytics onnx onnxslim opencv-python-headless
./scripts/download_yolo26_hand_pose.sh
```

AGPL applies to Ultralytics YOLO weights — see `models/YOLO26_LICENSE.txt`.
