#!/usr/bin/env bash
# A/B bench previous ONNX vs current best.onnx on your captured stills.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

PY="${YOLO_PY:-$ROOT/.venv-yolo/bin/python}"
OLD="${1:-models/yolo26_hand_pose_416.onnx}"   # stock / previous @416 (fair speed)
NEW="${2:-models/best.onnx}"                  # latest personal @416
LIMIT="${LIMIT:-300}"

# Tip: previous *personal* 416 was overwritten by the Kaggle download.
# Fair speed+quality @ same size:
#   ./scripts/debug/bench_models.sh models/yolo26_hand_pose_416.onnx models/best.onnx
# Previous personal @320 (will look faster because smaller input):
#   ./scripts/debug/bench_models.sh models/yolo26_hand_pose_personal_320.onnx models/best.onnx

[[ -x "$PY" ]] || { echo "need $PY (onnxruntime)"; exit 1; }
[[ -f "$OLD" ]] || { echo "missing OLD model: $OLD"; exit 1; }
[[ -f "$NEW" ]] || { echo "missing NEW model: $NEW"; exit 1; }

echo "OLD=$OLD"
echo "NEW=$NEW"
exec "$PY" scripts/debug/bench_onnx_models.py \
  --old "$OLD" \
  --new "$NEW" \
  --images data/personal_hands/raw/images \
  --limit "$LIMIT" \
  --out probe-out/bench_models.json
