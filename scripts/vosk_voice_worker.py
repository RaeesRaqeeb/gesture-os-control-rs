#!/usr/bin/env python3
"""Always-on mic → Vosk → JSON lines for gesture-os-daemon.

Emits one JSON object per line on stdout:
  {"ready": true, "model": "..."}
  {"text": "wake up buddy", "conf": 0.91}
  {"error": "..."}

Requires: vosk, and pw-record or parec for capture.
"""

from __future__ import annotations

import json
import os
import shutil
import ssl
import sys
import urllib.request
import zipfile
from pathlib import Path

_SAMPLE_RATE = 16000
_BLOCK_FRAMES = 4000
_MODEL_DIRNAME = "vosk-model-small-en-us-0.15"
_MODEL_URL = "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
_GRAMMAR = json.dumps(
    [
        "wake",
        "wake up",
        "wake up buddy",
        "wakeup buddy",
        "sleep",
        "sleep buddy",
        "sleep time",
        "sleep time buddy",
        "[unk]",
    ]
)


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _models_root() -> Path:
    env = os.environ.get("GESTURE_VOSK_MODEL")
    if env:
        p = Path(env)
        if p.is_dir():
            return p
    root = Path(os.environ.get("GESTURE_ROOT", Path(__file__).resolve().parents[1]))
    return root / "models" / _MODEL_DIRNAME


def ensure_vosk_model() -> Path:
    dest = _models_root()
    marker = dest / "am" / "final.mdl"
    if marker.is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    zip_path = dest.parent / f"{_MODEL_DIRNAME}.zip"
    try:
        import certifi

        ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ctx = ssl.create_default_context()
    tmp = zip_path.with_suffix(".part")
    with urllib.request.urlopen(_MODEL_URL, context=ctx, timeout=180) as resp, open(
        tmp, "wb"
    ) as fh:
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            fh.write(chunk)
    os.replace(tmp, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest.parent)
    if not marker.is_file():
        raise RuntimeError(f"vosk model extract failed under {dest}")
    return dest


def recorder_cmd() -> list[str]:
    pw = shutil.which("pw-record")
    if pw:
        return [
            pw,
            "--rate",
            str(_SAMPLE_RATE),
            "--channels",
            "1",
            "--format",
            "s16",
            "-",
        ]
    parec = shutil.which("parec")
    if parec:
        return [
            parec,
            "--rate",
            str(_SAMPLE_RATE),
            "--channels",
            "1",
            "--format",
            "s16le",
            "--raw",
        ]
    raise OSError(
        "No microphone capture tool: install PipeWire (pw-record) or PulseAudio (parec)"
    )


def main() -> int:
    try:
        from vosk import KaldiRecognizer, Model, SetLogLevel
    except ImportError as e:
        _emit({"error": f"vosk not installed: {e}. Run ./scripts/setup_vosk_voice.sh"})
        return 1

    SetLogLevel(-1)
    try:
        model_path = ensure_vosk_model()
        model = Model(str(model_path))
        rec = KaldiRecognizer(model, _SAMPLE_RATE, _GRAMMAR)
        rec.SetWords(True)
        cmd = recorder_cmd()
    except Exception as e:
        _emit({"error": f"{type(e).__name__}: {e}"})
        return 1

    _emit({"ready": True, "model": str(model_path), "capture": Path(cmd[0]).name})

    import subprocess

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdout is not None
    nbytes = _BLOCK_FRAMES * 2
    try:
        while True:
            data = proc.stdout.read(nbytes)
            if not data:
                break
            if not rec.AcceptWaveform(data):
                continue
            payload = json.loads(rec.Result() or "{}")
            text = str(payload.get("text") or "").strip()
            if not text:
                continue
            conf = 0.91
            words = payload.get("result") or []
            if words:
                conf = float(
                    sum(float(w.get("conf", 0.91)) for w in words) / max(len(words), 1)
                )
            _emit({"text": text, "conf": max(conf, 0.75)})
    finally:
        if proc.poll() is None:
            proc.terminate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
