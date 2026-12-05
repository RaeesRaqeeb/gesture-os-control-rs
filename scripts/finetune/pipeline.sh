#!/usr/bin/env bash
# Personal hand-pose fine-tune pipeline (append-safe).
#
# Layout (never deletes raw captures):
#   data/personal_hands/raw/images/     ← all collected JPEGs (append only)
#   data/personal_hands/dataset/        ← rebuilt from ALL raw each label run
#   data/personal_hands/hand_keypoints.yaml
#   models/checkpoints/yolo26_hand_pose_personal.pt
#   models/yolo26_hand_pose_{320,416}_4k+_data.onnx  (or personal_*.onnx / best.onnx)
#
# Usage:
#   ./scripts/finetune/pipeline.sh collect     # webcam capture (adds frames)
#   ./scripts/finetune/pipeline.sh label       # MediaPipe → YOLO labels (all raw)
#   ./scripts/finetune/pipeline.sh train       # local GPU if available, else CPU
#   ./scripts/finetune/pipeline.sh pack        # zip for Kaggle
#   ./scripts/finetune/pipeline.sh all-local   # label + train (after collect)
#   ./scripts/finetune/pipeline.sh all-kaggle  # label + pack (train on Kaggle)
#   ./scripts/finetune/pipeline.sh status
#
# Set MP_PY to a Python that has mediapipe + opencv (required for collect/label).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

if [[ -z "${MP_PY:-}" ]]; then
  for cand in \
    "$ROOT/.venv-yolo/bin/python" \
    "$ROOT/.venv/bin/python" \
    "$(command -v python3 || true)"; do
    if [[ -n "$cand" && -x "$cand" ]] && "$cand" -c 'import mediapipe' 2>/dev/null; then
      MP_PY="$cand"
      break
    fi
  done
fi
MP_PY="${MP_PY:-python3}"
YOLO_PY="${YOLO_PY:-$ROOT/.venv-yolo/bin/python}"
RAW="$ROOT/data/personal_hands/raw/images"
DATA="$ROOT/data/personal_hands/dataset"

pick_device() {
  if [[ -n "${DEVICE:-}" && "${DEVICE}" != "auto" ]]; then
    echo "$DEVICE"
    return
  fi
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    echo 0
  else
    echo cpu
  fi
}

cmd_status() {
  echo "==> personal hands status"
  echo "raw images: $(find "$RAW" -type f 2>/dev/null | wc -l)"
  if [[ -d "$RAW" ]]; then
    echo "raw by pose prefix:"
    find "$RAW" -type f -printf '%f\n' 2>/dev/null \
      | sed 's/_[0-9].*//' | sort | uniq -c | sort -rn || true
  fi
  echo "dataset train: $(find "$DATA/images/train" -type f 2>/dev/null | wc -l)"
  echo "dataset val:   $(find "$DATA/images/val" -type f 2>/dev/null | wc -l)"
  echo -n "GPU: "
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L 2>/dev/null; then
    :
  else
    echo "(none — use Kaggle pack)"
  fi
  echo "personal.pt: $( [[ -f models/checkpoints/yolo26_hand_pose_personal.pt ]] && echo yes || echo no )"
  echo "416_4k+_data.onnx: $( [[ -f models/yolo26_hand_pose_416_4k+_data.onnx ]] && echo yes || echo no )"
  echo "320_4k+_data.onnx: $( [[ -f models/yolo26_hand_pose_320_4k+_data.onnx ]] && echo yes || echo no )"
  echo "personal_416.onnx: $( [[ -f models/yolo26_hand_pose_personal_416.onnx ]] && echo yes || echo no )"
  echo "best.onnx: $( [[ -f models/best.onnx ]] && echo yes || echo no )"
  echo "MP_PY: $MP_PY"
}

cmd_collect() {
  echo "==> COLLECT (appends into $RAW — previous frames kept)"
  echo "Focus poses: right_middle (INDEX up!), right_pinch, right_release, left_ok, left_open, left_index"
  echo "SPACE=save  n=next pose  q=quit"
  if [[ ! -x "$MP_PY" ]]; then
    echo "ERROR: MediaPipe/OpenCV python not found at MP_PY=$MP_PY"
    exit 1
  fi
  "$MP_PY" scripts/finetune/collect_hand_frames.py --camera "${CAMERA:-0}"
  cmd_status
  echo "Next: ./scripts/finetune/pipeline.sh label"
}

cmd_label() {
  echo "==> LABEL all raw images with MediaPipe (rebuilds dataset/, keeps raw/)"
  if [[ ! -x "$MP_PY" ]]; then
    echo "ERROR: need mediapipe python at MP_PY=$MP_PY"
    exit 1
  fi
  n_raw=$(find "$RAW" -type f 2>/dev/null | wc -l)
  if [[ "$n_raw" -lt 1 ]]; then
    echo "ERROR: no images in $RAW — run collect first"
    exit 1
  fi
  # Backup previous dataset labels snapshot (optional safety)
  if [[ -d "$DATA" ]]; then
    bak="$ROOT/data/personal_hands/dataset_bak_$(date +%Y%m%d_%H%M%S)"
    echo "==> backing up previous dataset → $bak"
    cp -a "$DATA" "$bak"
  fi
  "$MP_PY" scripts/finetune/mp_pseudo_label.py
  cmd_status
  echo "Next: ./scripts/finetune/pipeline.sh train   # or pack for Kaggle"
}

cmd_train() {
  DEV="$(pick_device)"
  echo "==> TRAIN device=$DEV (CONTINUE=${CONTINUE:-auto})"
  if [[ "$DEV" == "cpu" ]]; then
    echo "WARNING: no NVIDIA GPU detected — CPU train is slow."
    echo "         Prefer: ./scripts/finetune/pipeline.sh pack  then Kaggle GPU."
    if [[ "${FORCE_CPU:-0}" != "1" ]]; then
      echo "Re-run with FORCE_CPU=1 to train on CPU anyway, or use pack."
      exit 2
    fi
  fi
  # Quadro T2000-friendly defaults; override with env.
  EPOCHS="${EPOCHS:-80}"
  IMGSZ="${IMGSZ:-416}"
  EXPORT_IMGSZ="${EXPORT_IMGSZ:-416}"
  if [[ "$DEV" == "cpu" ]]; then
    BATCH="${BATCH:-4}"
  else
    BATCH="${BATCH:-8}"
  fi
  DEVICE="$DEV" EPOCHS="$EPOCHS" IMGSZ="$IMGSZ" EXPORT_IMGSZ="$EXPORT_IMGSZ" \
    BATCH="$BATCH" CONTINUE="${CONTINUE:-auto}" \
    ./scripts/finetune/train_yolo_hand.sh
  # Convenience copies for session testing (4k+ naming + best.onnx)
  if [[ -f models/yolo26_hand_pose_personal_416.onnx ]]; then
    cp -f models/yolo26_hand_pose_personal_416.onnx models/yolo26_hand_pose_416_4k+_data.onnx
    cp -f models/yolo26_hand_pose_personal_416.onnx models/best_4k+_data.onnx
    cp -f models/yolo26_hand_pose_personal_416.onnx models/best.onnx
    echo "==> updated best.onnx / *_4k+_data.onnx ← personal_416"
  fi
  if [[ -f models/yolo26_hand_pose_personal_320.onnx ]]; then
    cp -f models/yolo26_hand_pose_personal_320.onnx models/yolo26_hand_pose_320_4k+_data.onnx
  fi
  echo "Test:"
  echo "  export GESTURE_INFER=ort GESTURE_MODEL=models/best.onnx"
  echo "  cargo run -p gesture-os-daemon --bin gesture-os-session --release -- --screen 1920x1080 --camera 0 --arm"
}

cmd_pack() {
  echo "==> PACK for Kaggle (includes full dataset + base + personal.pt if present)"
  ./scripts/finetune/pack_kaggle_dataset.sh "$ROOT/personal_hands_kaggle.zip"
  # Also add personal weights into the zip if present (continue on Kaggle)
  if [[ -f models/checkpoints/yolo26_hand_pose_personal.pt ]]; then
    STAGE=$(mktemp -d)
    trap 'rm -rf "$STAGE"' RETURN
    unzip -q -o "$ROOT/personal_hands_kaggle.zip" -d "$STAGE"
    mkdir -p "$STAGE/personal_hands"
    cp -f models/checkpoints/yolo26_hand_pose_personal.pt \
      "$STAGE/personal_hands/yolo26_hand_pose_personal.pt"
    ( cd "$STAGE" && zip -qr "$ROOT/personal_hands_kaggle.zip" personal_hands )
    echo "==> added yolo26_hand_pose_personal.pt for continued fine-tune"
  fi
  ls -lh "$ROOT/personal_hands_kaggle.zip"
  echo "Upload zip as Kaggle Dataset → GPU notebook → scripts/finetune/kaggle_train_hand_pose.py"
}

cmd_all_local() {
  cmd_label
  cmd_train
}

cmd_all_kaggle() {
  cmd_label
  cmd_pack
}

usage() {
  sed -n '2,20p' "$0" | sed 's/^# \?//'
}

case "${1:-}" in
  collect) cmd_collect ;;
  label) cmd_label ;;
  train) cmd_train ;;
  pack) cmd_pack ;;
  all-local) cmd_all_local ;;
  all-kaggle) cmd_all_kaggle ;;
  status) cmd_status ;;
  *) usage; exit 1 ;;
esac
