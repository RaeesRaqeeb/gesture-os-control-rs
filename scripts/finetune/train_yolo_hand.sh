#!/usr/bin/env bash
# Fine-tune YOLO hand-pose on MediaPipe-pseudo-labeled personal frames, then
# export ONNX for gesture-os-session (ort backend).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

DATA_YAML="${DATA_YAML:-$ROOT/data/personal_hands/hand_keypoints.yaml}"
EPOCHS="${EPOCHS:-50}"
IMGSZ="${IMGSZ:-416}"
EXPORT_IMGSZ="${EXPORT_IMGSZ:-320}"
BATCH="${BATCH:-8}"
DEVICE="${DEVICE:-cpu}"  # use 0 for NVIDIA GPU if available
NAME="${NAME:-personal_hand_pose}"

if [[ ! -f "$DATA_YAML" ]]; then
  echo "ERROR: missing $DATA_YAML — run collect_hand_frames.py then mp_pseudo_label.py"
  exit 1
fi

PY=""
if [[ -x "$ROOT/.venv-yolo/bin/python" ]]; then
  PY="$ROOT/.venv-yolo/bin/python"
elif command -v python3 >/dev/null && python3 -c 'import ultralytics' 2>/dev/null; then
  PY=python3
else
  echo "ERROR: need ultralytics. Example:"
  echo "  uv venv .venv-yolo && .venv-yolo/bin/uv pip install ultralytics onnx onnxslim"
  exit 1
fi

# CONTINUE=1 (default if personal.pt exists): keep fine-tuning previous personal weights.
# CONTINUE=0: start from base poptoz hand checkpoint again.
PERSONAL_CKPT="$ROOT/models/checkpoints/yolo26_hand_pose_personal.pt"
BASE_CKPT="$ROOT/models/checkpoints/yolo26_hand_pose.pt"
CONTINUE="${CONTINUE:-auto}"

if [[ "$CONTINUE" == "auto" ]]; then
  if [[ -f "$PERSONAL_CKPT" ]]; then CONTINUE=1; else CONTINUE=0; fi
fi

if [[ "$CONTINUE" == "1" && -f "$PERSONAL_CKPT" ]]; then
  CKPT="$PERSONAL_CKPT"
  echo "==> continuing from previous personal weights: $CKPT"
else
  CKPT="$BASE_CKPT"
  if [[ ! -f "$CKPT" ]]; then
    echo "==> base checkpoint missing; downloading poptoz hand-pose .pt"
    ./scripts/download_yolo26_hand_pose.sh
  fi
  if [[ ! -f "$CKPT" ]]; then
    CKPT="yolo26n-pose.pt"
    echo "==> falling back to $CKPT (downloaded by ultralytics on first use)"
  fi
  echo "==> training from base: $CKPT"
fi

if [[ "${DEVICE}" == "auto" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    DEVICE=0
  else
    DEVICE=cpu
  fi
fi

RUN_DIR="$ROOT/runs/pose/$NAME"
echo "==> train: data=$DATA_YAML epochs=$EPOCHS imgsz=$IMGSZ batch=$BATCH device=$DEVICE ckpt=$CKPT"
"$PY" - <<PY
from ultralytics import YOLO
from pathlib import Path
import shutil

model = YOLO("$CKPT")
results = model.train(
    data="$DATA_YAML",
    epochs=int("$EPOCHS"),
    imgsz=int("$IMGSZ"),
    batch=int("$BATCH"),
    device="$DEVICE",
    project=str(Path("$ROOT") / "runs" / "pose"),
    name="$NAME",
    exist_ok=True,
    patience=15,
    pretrained=True,
    # Frames were collected mirrored (selfie); random flip would break tip geometry.
    fliplr=0.0,
)
best = Path(results.save_dir) / "weights" / "best.pt"
print("best weights:", best)
# Export live-friendly ONNX
m2 = YOLO(str(best))
for sz in sorted({int("$EXPORT_IMGSZ"), int("$IMGSZ")}):
    p = m2.export(format="onnx", imgsz=sz, nms=False, simplify=True, opset=17)
    src = Path(p)
    dst = Path("$ROOT") / "models" / f"yolo26_hand_pose_personal_{sz}.onnx"
    shutil.copy2(src, dst)
    print("wrote", dst, dst.stat().st_size)
# Also copy best.pt into checkpoints for later re-exports
ck = Path("$ROOT") / "models" / "checkpoints" / "yolo26_hand_pose_personal.pt"
ck.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(best, ck)
print("wrote", ck)
PY

echo ""
echo "==> Done. Run the personal model with:"
echo "  export GESTURE_INFER=ort"
echo "  export GESTURE_MODEL=$ROOT/models/yolo26_hand_pose_personal_${EXPORT_IMGSZ}.onnx"
echo "  cargo run -p gesture-os-daemon --bin gesture-os-session --release -- --arm"
