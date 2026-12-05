#!/usr/bin/env bash
# Download / export YOLO26 hand-pose ONNX for the ort backend.
# Prefers a CPU-friendly imgsz=320 export from the community hand-finetuned .pt.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODELS="$ROOT/models"
CKPT="$MODELS/checkpoints"
mkdir -p "$MODELS" "$CKPT"

# Community YOLO26s-pose hand fine-tune (MediaPipe-order 21 kpts):
#   GitHub: https://github.com/vbalab/YOLO26s-pose-hands
#   HF (this script): poptoz/yolo26-hand-pose-face-detection
# Weights inherit Ultralytics AGPL-3.0 (or Ultralytics Enterprise). See models/README.md.
REPO="${YOLO26_HF_REPO:-poptoz/yolo26-hand-pose-face-detection}"
IMGSZ="${YOLO26_IMGSZ:-320}" # 320 (default, faster CPU) | 416 | 640

echo "==> license: Ultralytics YOLO26 base → AGPL-3.0 (or Enterprise)"
echo "    GitHub fine-tune: https://github.com/vbalab/YOLO26s-pose-hands"
echo "    HF weights: https://huggingface.co/${REPO}"

PT="$CKPT/yolo26_hand_pose.pt"
PT_URL="https://huggingface.co/${REPO}/resolve/main/checkpoints/yolo26_hand_pose.pt"
if [[ ! -f "$PT" ]]; then
  echo "==> downloading checkpoint $PT"
  curl -L --fail --retry 3 -o "$PT.part" "$PT_URL"
  mv "$PT.part" "$PT"
fi

OUT="$MODELS/yolo26_hand_pose_${IMGSZ}.onnx"
if [[ -f "$OUT" ]]; then
  echo "==> already present: $OUT ($(du -h "$OUT" | awk '{print $1}'))"
else
  PY=""
  if [[ -x "$ROOT/.venv-yolo/bin/python" ]]; then
    PY="$ROOT/.venv-yolo/bin/python"
  elif command -v python3 >/dev/null && python3 -c 'import ultralytics' 2>/dev/null; then
    PY=python3
  fi
  if [[ -n "$PY" ]]; then
    echo "==> exporting ONNX imgsz=$IMGSZ nms=False via $PY"
    "$PY" - <<PY
from ultralytics import YOLO
from pathlib import Path
import shutil
m = YOLO("$PT")
p = m.export(format="onnx", imgsz=int("$IMGSZ"), nms=False, simplify=True, opset=17)
src = Path(p)
dst = Path("$OUT")
shutil.move(str(src), str(dst))
print("wrote", dst, dst.stat().st_size)
PY
  else
    echo "==> ultralytics not found; downloading HF fp16 640 as fallback"
    FILE="yolo26_hand_pose_fp16.onnx"
    URL="https://huggingface.co/${REPO}/resolve/main/models/${FILE}"
    curl -L --fail --retry 3 -o "$MODELS/$FILE.part" "$URL"
    mv "$MODELS/$FILE.part" "$MODELS/$FILE"
    echo "    wrote $MODELS/$FILE — for 320 export: uv venv .venv-yolo && uv pip install ultralytics onnx onnxslim && re-run"
  fi
fi

# Also keep the published fp16 640 around if missing (optional accuracy baseline).
FP16="$MODELS/yolo26_hand_pose_fp16.onnx"
if [[ ! -f "$FP16" ]]; then
  echo "==> downloading fp16 640 baseline"
  curl -L --fail --retry 3 -o "$FP16.part" \
    "https://huggingface.co/${REPO}/resolve/main/models/yolo26_hand_pose_fp16.onnx"
  mv "$FP16.part" "$FP16"
fi

cat > "$MODELS/YOLO26_LICENSE.txt" <<EOF
Models under models/yolo26_hand_pose_*.onnx (+ checkpoints/*.pt)
Upstream: https://huggingface.co/${REPO}
Base: Ultralytics YOLO26s-pose — AGPL-3.0 (https://www.ultralytics.com/license)
      or Ultralytics Enterprise License for closed-source use.
Dataset: Ultralytics Hand Keypoints (MediaPipe-generated labels).
Default live export: imgsz=${IMGSZ} NMS-free ONNX (same weights, smaller input for CPU FPS).

Note: no public YOLO26n-hand ONNX was available; stock yolo26n-pose is COCO body (17 kpts),
not hands. Speed comes from smaller imgsz export of the hand-finetuned s weights.
EOF

echo "==> wrote models/YOLO26_LICENSE.txt"
echo "==> session prefers models/yolo26_hand_pose_320.onnx when present"
echo "==> run: cargo run -p gesture-os-daemon --bin gesture-os-session --release -- --arm"
