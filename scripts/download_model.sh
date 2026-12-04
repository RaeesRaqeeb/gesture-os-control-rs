#!/usr/bin/env bash
# Download MediaPipe Hand Landmarker lite and attempt ONNX conversion.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODELS="$ROOT/models"
mkdir -p "$MODELS"

TFLITE_URL="${TFLITE_URL:-https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task}"
OUT_TASK="$MODELS/hand_landmarker.task"
OUT_ONNX="$MODELS/hand_landmarker_lite.onnx"

echo "==> downloading Hand Landmarker task bundle"
if [[ ! -f "$OUT_TASK" ]]; then
  curl -L --fail --retry 3 -o "$OUT_TASK.part" "$TFLITE_URL"
  mv "$OUT_TASK.part" "$OUT_TASK"
else
  echo "    already present: $OUT_TASK"
fi

echo "==> task file is a zip; extract embedded .tflite if present"
TMP="$MODELS/.task_extract"
rm -rf "$TMP"
mkdir -p "$TMP"
if unzip -l "$OUT_TASK" >/dev/null 2>&1; then
  unzip -qo "$OUT_TASK" -d "$TMP" || true
  find "$TMP" -name '*.tflite' -print
  TFLITE="$(find "$TMP" -name '*hand*landmark*.tflite' | head -n1 || true)"
  if [[ -n "${TFLITE:-}" ]]; then
    cp -f "$TFLITE" "$MODELS/hand_landmarker_lite.tflite"
    echo "    wrote models/hand_landmarker_lite.tflite"
  fi
fi

if command -v python3 >/dev/null && python3 -c 'import onnx' 2>/dev/null; then
  echo "==> attempting conversion via scripts/quantize_onnx.py helpers"
  python3 "$ROOT/scripts/convert_tflite_hint.py" || true
else
  echo "==> Python onnx tooling not installed; leaving .task/.tflite for offline conversion"
  echo "    On a workstation: pip install onnx onnxruntime tf2onnx"
  echo "    Then convert the extracted TFLite → ONNX and run scripts/quantize_onnx.py"
fi

if [[ -f "$OUT_ONNX" ]]; then
  echo "==> ready: $OUT_ONNX"
else
  cat > "$MODELS/CONVERSION_TODO.txt" <<EOF
Place a quantized ONNX hand landmarker at:
  $OUT_ONNX

Source task downloaded to:
  $OUT_TASK

Build Rust with: cargo build -p gesture-os-daemon --features ort --release
Until then, use: gesture-os-session --dry-run
EOF
  echo "==> wrote models/CONVERSION_TODO.txt (ONNX not produced in this environment)"
fi
