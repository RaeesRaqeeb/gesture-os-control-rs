#!/usr/bin/env bash
# Live gesture-os-session with ORT CUDA EP on NVIDIA (Quadro T2000).
#
# Without these CUDA/cuDNN libs on the loader path, ort-cuda silently falls back
# to CPU and best.onnx @416 runs ~70 ms (~14 FPS) — slower than MediaPipe CPU.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
. "$HOME/.cargo/env" 2>/dev/null || true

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
if [[ ${#LIBDIRS[@]} -eq 0 ]]; then
  echo "no CUDA libs under .venv-ort-cuda — re-run ./scripts/setup_ort_cuda_libs.sh" >&2
  exit 1
fi
export LD_LIBRARY_PATH="$(IFS=:; echo "${LIBDIRS[*]}"):${LD_LIBRARY_PATH:-}"
export GESTURE_CUDA_LIB="${GESTURE_CUDA_LIB:-$(printf '%s\n' "${LIBDIRS[@]}" | grep '/nvidia/cu13/lib$' | head -1)}"
export GESTURE_CUDNN_LIB="${GESTURE_CUDNN_LIB:-$(printf '%s\n' "${LIBDIRS[@]}" | grep '/nvidia/cudnn/lib$' | head -1)}"

export GESTURE_INFER="${GESTURE_INFER:-ort}"
export GESTURE_ORT_EP="${GESTURE_ORT_EP:-cuda}"
export GESTURE_POINTER="${GESTURE_POINTER:-rel}"
export GESTURE_MODEL="${GESTURE_MODEL:-models/best.onnx}"
# Hand-relative trackpad + tip-touch pinches (override as needed).
export GESTURE_ROI_MARGIN="${GESTURE_ROI_MARGIN:-0.05}"
export GESTURE_POINTER_GAIN="${GESTURE_POINTER_GAIN:-2.0}"
export GESTURE_PINCH_THRESHOLD="${GESTURE_PINCH_THRESHOLD:-0.14}"

BIN="${GESTURE_BIN:-$ROOT/target/release/gesture-os-session}"
if [[ ! -x "$BIN" ]]; then
  echo "==> building release with ort-cuda"
  cargo build --release -p gesture-os-daemon --features ort-cuda
fi

echo "CUDA_LIB=$GESTURE_CUDA_LIB"
echo "CUDNN_LIB=$GESTURE_CUDNN_LIB"
echo "MODEL=$GESTURE_MODEL"
echo "bin=$BIN"
exec "$BIN" "$@"
