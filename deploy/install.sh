#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PREFIX="${PREFIX:-$HOME/.local}"

echo "==> building release binaries (ort-cuda)"
cargo build --release -p gesture-os-daemon --features ort-cuda --manifest-path "$ROOT/Cargo.toml"

echo "==> ensuring Vosk + CUDA helper envs"
"$ROOT/scripts/setup_vosk_voice.sh"
"$ROOT/scripts/setup_ort_cuda_libs.sh" || true
chmod +x "$ROOT/scripts/run_daemon_cuda.sh" "$ROOT/scripts/vosk_voice_worker.py"

mkdir -p "$PREFIX/bin"
install -m 755 "$ROOT/target/release/gesture-os-daemon" "$PREFIX/bin/"
install -m 755 "$ROOT/target/release/gesture-os-session" "$PREFIX/bin/"

UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
mkdir -p "$UNIT_DIR"
# Point WorkingDirectory at this checkout
sed "s|%h/gesture-os-control-rs|$ROOT|g" \
  "$ROOT/deploy/gesture-os-control.service" >"$UNIT_DIR/gesture-os-control.service"

echo "==> installed to $PREFIX/bin"
echo "Linux permissions reminder:"
echo "  - add user to 'input' group OR ACL on /dev/uinput (see README)"
echo "  - camera: member of 'video' group"
echo "  - mic: PipeWire pw-record or PulseAudio parec"
echo
echo "Foreground (GPU + voice):"
echo "  $ROOT/scripts/run_daemon_cuda.sh"
echo
echo "Background (systemd user):"
echo "  systemctl --user daemon-reload"
echo "  systemctl --user enable --now gesture-os-control.service"
echo "  journalctl --user -u gesture-os-control.service -f"
echo
echo "Voice: say \"wake up buddy\" to start, \"sleep buddy\" to stop."
