#!/usr/bin/env bash
# Download YOLO26 hand-pose ONNX (21 MediaPipe-style keypoints) for the ort backend.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODELS="$ROOT/models"
mkdir -p "$MODELS"

# poptoz fine-tune of Ultralytics YOLO26s-pose on Hand Keypoints (MediaPipe order).
# Weights inherit Ultralytics AGPL-3.0 (or Ultralytics Enterprise). See models/README.md.
REPO="${YOLO26_HF_REPO:-poptoz/yolo26-hand-pose-face-detection}"
VARIANT="${YOLO26_VARIANT:-fp16}" # fp16 | fp32
FILE="yolo26_hand_pose_${VARIANT}.onnx"
URL="https://huggingface.co/${REPO}/resolve/main/models/${FILE}"
OUT="$MODELS/$FILE"

echo "==> downloading $FILE"
echo "    source: $URL"
echo "    license: Ultralytics YOLO26 base → AGPL-3.0 (or Enterprise); training code MIT (poptoz)"
if [[ -f "$OUT" ]]; then
  echo "    already present: $OUT ($(du -h "$OUT" | awk '{print $1}'))"
else
  curl -L --fail --retry 3 -o "$OUT.part" "$URL"
  mv "$OUT.part" "$OUT"
  echo "    wrote $OUT ($(du -h "$OUT" | awk '{print $1}'))"
fi

cat > "$MODELS/YOLO26_LICENSE.txt" <<EOF
Model file: $FILE
Upstream: https://huggingface.co/${REPO}
Base: Ultralytics YOLO26s-pose — AGPL-3.0 (https://www.ultralytics.com/license)
          or Ultralytics Enterprise License for closed-source use.
Hand keypoints dataset: Ultralytics Hand Keypoints (MediaPipe-generated labels).
poptoz training/export scripts: MIT (per model card).

If you redistribute a binary that links this model/weights under AGPL-3.0,
ensure your compliance obligations are met (or obtain an Enterprise license).
EOF

echo "==> wrote models/YOLO26_LICENSE.txt"
echo "==> run with: GESTURE_INFER=ort cargo run -p gesture-os-daemon --bin gesture-os-session --release -- --arm"
