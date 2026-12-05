#!/usr/bin/env bash
# Background voice supervisor: "wake up buddy" starts CUDA session, "sleep buddy" stops it.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
. "$HOME/.cargo/env" 2>/dev/null || true

# CUDA libs for the session child
if [[ ! -d .venv-ort-cuda ]]; then
  echo "==> .venv-ort-cuda missing — running setup_ort_cuda_libs.sh"
  "$ROOT/scripts/setup_ort_cuda_libs.sh"
fi
mapfile -t LIBDIRS < <(python3 - <<'PY'
from pathlib import Path
root = Path(".venv-ort-cuda")
dirs = sorted({
    str(p.parent)
    for pat in ("libcudart.so*", "libcudnn.so*", "libcurand.so*", "libcublasLt.so*")
    for p in root.rglob(pat)
})
print("\n".join(dirs))
PY
)
export LD_LIBRARY_PATH="$(IFS=:; echo "${LIBDIRS[*]}"):${LD_LIBRARY_PATH:-}"
export GESTURE_CUDA_LIB="${GESTURE_CUDA_LIB:-$(printf '%s\n' "${LIBDIRS[@]}" | grep '/nvidia/cu13/lib$' | head -1)}"
export GESTURE_CUDNN_LIB="${GESTURE_CUDNN_LIB:-$(printf '%s\n' "${LIBDIRS[@]}" | grep '/nvidia/cudnn/lib$' | head -1)}"
export GESTURE_INFER=ort
export GESTURE_ORT_EP=cuda
export GESTURE_POINTER="${GESTURE_POINTER:-rel}"
export GESTURE_MODEL="${GESTURE_MODEL:-models/best.onnx}"
export GESTURE_ROOT="$ROOT"
export GESTURE_DAEMON_CUDA=1
# Defaults via env so CLI `--screen` / `--camera` in "$@" are not duplicated.
export GESTURE_SCREEN="${GESTURE_SCREEN:-1920x1080}"
export GESTURE_CAMERA="${GESTURE_CAMERA:-0}"

# Vosk mic
if [[ ! -x .venv-vosk/bin/python ]]; then
  echo "==> .venv-vosk missing — running setup_vosk_voice.sh"
  "$ROOT/scripts/setup_vosk_voice.sh"
fi
export GESTURE_VOSK_PYTHON="${GESTURE_VOSK_PYTHON:-$ROOT/.venv-vosk/bin/python}"

DAEMON="${GESTURE_DAEMON_BIN:-$ROOT/target/release/gesture-os-daemon}"
SESSION="${GESTURE_SESSION_BIN:-$ROOT/target/release/gesture-os-session}"
if [[ ! -x "$DAEMON" || ! -x "$SESSION" ]]; then
  echo "==> building release with ort-cuda"
  cargo build --release -p gesture-os-daemon --features ort-cuda
fi

echo "daemon=$DAEMON"
echo "session=$SESSION"
echo "screen=$GESTURE_SCREEN camera=$GESTURE_CAMERA"
echo "CUDA_LIB=$GESTURE_CUDA_LIB"
echo "VOSK_PYTHON=$GESTURE_VOSK_PYTHON"
echo "Say:  wake up buddy   → start GPU session"
echo "Say:  sleep buddy     → stop session"
exec "$DAEMON" \
  --session-bin "$SESSION" \
  --root "$ROOT" \
  --cuda \
  "$@"
