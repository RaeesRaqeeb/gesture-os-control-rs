#!/usr/bin/env bash
# Install a small venv with vosk + download the English wake/sleep model.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
VENV="${GESTURE_VOSK_VENV:-$ROOT/.venv-vosk}"

if [[ ! -d "$VENV" ]]; then
  echo "==> creating $VENV"
  python3 -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
pip install -U pip wheel
pip install 'vosk>=0.3.45' certifi

export GESTURE_ROOT="$ROOT"
python3 - <<'PY'
import importlib.util
from pathlib import Path
spec = importlib.util.spec_from_file_location(
    "vosk_voice_worker", Path("scripts/vosk_voice_worker.py")
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
path = mod.ensure_vosk_model()
print(f"vosk model ready: {path}")
PY

echo
echo "Vosk voice ready."
echo "  python: $VENV/bin/python"
echo "  model:  $ROOT/models/vosk-model-small-en-us-0.15"
echo "  mic:    needs pw-record (PipeWire) or parec (PulseAudio)"
