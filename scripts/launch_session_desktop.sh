#!/usr/bin/env bash
# Desktop launcher: start the CUDA gesture session (no voice daemon).
# Close the terminal or press Ctrl+C to stop.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
. "$HOME/.cargo/env" 2>/dev/null || true

export GESTURE_SCREEN="${GESTURE_SCREEN:-1920x1080}"
export GESTURE_CAMERA="${GESTURE_CAMERA:-0}"

echo "Gesture OS Control — CUDA session"
echo "  screen=$GESTURE_SCREEN  camera=$GESTURE_CAMERA"
echo "  Stop: Ctrl+C in this window"
echo

exec "$ROOT/scripts/run_session_cuda.sh" \
  --screen "$GESTURE_SCREEN" \
  --camera "$GESTURE_CAMERA" \
  --arm
