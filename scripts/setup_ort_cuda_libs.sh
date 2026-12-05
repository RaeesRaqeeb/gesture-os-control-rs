#!/usr/bin/env bash
# Install CUDA 13 + cuDNN 9 shared libs for the Rust ORT CUDA EP (Quadro T2000 etc.).
# Creates .venv-ort-cuda/ — used by run_session_cuda.sh and onnx.rs preload.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if ! command -v uv >/dev/null 2>&1; then
  echo "need uv (https://docs.astral.sh/uv/)" >&2
  exit 1
fi

if [[ ! -d .venv-ort-cuda ]]; then
  uv venv .venv-ort-cuda
fi
uv pip install --python .venv-ort-cuda 'onnxruntime-gpu[cuda,cudnn]'

python3 - <<'PY'
from pathlib import Path
root = Path(".venv-ort-cuda")
cuda = next(root.rglob("libcudart.so.13"), None)
cudnn = next(root.rglob("libcudnn.so.9"), None)
print("CUDA lib dir:", cuda.parent if cuda else "(missing)")
print("cuDNN lib dir:", cudnn.parent if cudnn else "(missing)")
if not cuda or not cudnn:
    raise SystemExit("CUDA/cuDNN install incomplete")
PY

echo
echo "OK — run live GPU session with:"
echo "  ./scripts/run_session_cuda.sh --screen 1920x1080 --camera 0 --arm"
