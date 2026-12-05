#!/usr/bin/env bash
# Zip personal_hands dataset + base .pt for a Kaggle Dataset upload.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-$ROOT/personal_hands_kaggle.zip}"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

DATA="$ROOT/data/personal_hands/dataset"
CKPT="$ROOT/models/checkpoints/yolo26_hand_pose.pt"

[[ -d "$DATA/images/train" ]] || { echo "ERROR: missing $DATA — run collect + mp_pseudo_label first"; exit 1; }
[[ -f "$CKPT" ]] || { echo "ERROR: missing $CKPT — run ./scripts/download_yolo26_hand_pose.sh"; exit 1; }

mkdir -p "$STAGE/personal_hands"
cp -a "$DATA" "$STAGE/personal_hands/dataset"
cp -a "$CKPT" "$STAGE/personal_hands/yolo26_hand_pose.pt"
# Continue fine-tune on Kaggle from previous personal weights when present.
PERSONAL="$ROOT/models/checkpoints/yolo26_hand_pose_personal.pt"
if [[ -f "$PERSONAL" ]]; then
  cp -a "$PERSONAL" "$STAGE/personal_hands/yolo26_hand_pose_personal.pt"
fi

# Drop absolute-path yaml; Kaggle notebook regenerates it.
rm -f "$STAGE/personal_hands/hand_keypoints.yaml"

n_train=$(find "$STAGE/personal_hands/dataset/images/train" -type f | wc -l)
n_val=$(find "$STAGE/personal_hands/dataset/images/val" -type f | wc -l)
echo "packing train=$n_train val=$n_val + base pt → $OUT"
( cd "$STAGE" && zip -qr "$OUT" personal_hands )
ls -lh "$OUT"
echo "Upload $OUT as a Kaggle Dataset, then run scripts/finetune/kaggle_train_hand_pose.py in a GPU notebook."
