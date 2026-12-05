#!/usr/bin/env bash
# Live gesture-os-session on CPU ORT (no CUDA).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
. "$HOME/.cargo/env" 2>/dev/null || true

export GESTURE_INFER="${GESTURE_INFER:-ort}"
export GESTURE_ORT_EP=cpu
export GESTURE_POINTER="${GESTURE_POINTER:-rel}"
export GESTURE_MODEL="${GESTURE_MODEL:-models/best.onnx}"
# Avoid accidental CUDA preload from a prior shell.
unset GESTURE_CUDA_LIB GESTURE_CUDNN_LIB || true

BIN="${GESTURE_BIN:-$ROOT/target/release/gesture-os-session}"
if [[ ! -x "$BIN" ]]; then
  echo "==> building release (CPU ORT)"
  cargo build --release -p gesture-os-daemon
fi

echo "EP=cpu MODEL=$GESTURE_MODEL"
echo "bin=$BIN"
exec "$BIN" "$@"
