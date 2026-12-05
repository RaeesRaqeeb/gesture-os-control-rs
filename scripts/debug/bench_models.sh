#!/usr/bin/env bash
# A/B bench previous ONNX vs current best.onnx on your captured stills.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

PY="${YOLO_PY:-$ROOT/.venv-yolo/bin/python}"
OLD="${1:-models/yolo26_hand_pose_416.onnx}"              # stock @416
NEW="${2:-models/yolo26_hand_pose_416_4k+_data.onnx}"    # personal 4k+ @416
LIMIT="${LIMIT:-300}"
DEVICE="${DEVICE:-cpu}"  # cpu | cuda  (Quadro T2000: DEVICE=cuda)

# Fair speed+quality @ same imgsz:
#   ./scripts/debug/bench_models.sh models/yolo26_hand_pose_416.onnx models/yolo26_hand_pose_416_4k+_data.onnx
# Speed vs quality (320 vs 416 — not apples-to-apples):
#   ./scripts/debug/bench_models.sh models/yolo26_hand_pose_320_4k+_data.onnx models/yolo26_hand_pose_416_4k+_data.onnx
# GPU (needs onnxruntime-gpu in the venv, or use ./scripts/bench_ort_gpu.sh):
#   DEVICE=cuda ./scripts/debug/bench_models.sh

[[ -x "$PY" ]] || { echo "need $PY (onnxruntime)"; exit 1; }
[[ -f "$OLD" ]] || { echo "missing OLD model: $OLD"; exit 1; }
[[ -f "$NEW" ]] || { echo "missing NEW model: $NEW"; exit 1; }

echo "OLD=$OLD"
echo "NEW=$NEW"
echo "DEVICE=$DEVICE"
exec "$PY" scripts/debug/bench_onnx_models.py \
  --old "$OLD" \
  --new "$NEW" \
  --images data/personal_hands/raw/images \
  --limit "$LIMIT" \
  --device "$DEVICE" \
  --out "probe-out/bench_models_${DEVICE}.json"
