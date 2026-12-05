#!/usr/bin/env bash
# Install binaries + clickable Desktop icons for CPU and CUDA (no voice mic).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PREFIX="${PREFIX:-$HOME/.local}"
DESKTOP_DIR="${XDG_DESKTOP_DIR:-$HOME/Desktop}"
APPS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"

install_desktop() {
  local src="$1"
  local name="$2"
  sed "s|PLACEHOLDER_ROOT|$ROOT|g" "$src" >"$APPS_DIR/$name"
  install -m 755 "$APPS_DIR/$name" "$DESKTOP_DIR/$name"
  gio set "$DESKTOP_DIR/$name" metadata::trusted true 2>/dev/null || true
  chmod +x "$DESKTOP_DIR/$name"
  echo "  $DESKTOP_DIR/$name"
}

echo "==> stopping voice systemd unit if present (mic daemon not used by default)"
systemctl --user stop gesture-os-control.service 2>/dev/null || true
systemctl --user disable gesture-os-control.service 2>/dev/null || true

echo "==> building release binaries (ort-cuda; also usable with GESTURE_ORT_EP=cpu)"
. "$HOME/.cargo/env" 2>/dev/null || true
cargo build --release -p gesture-os-daemon --features ort-cuda --manifest-path "$ROOT/Cargo.toml"

echo "==> ensuring CUDA helper libs (for GPU launcher)"
"$ROOT/scripts/setup_ort_cuda_libs.sh" || true
chmod +x \
  "$ROOT/scripts/run_session_cpu.sh" \
  "$ROOT/scripts/run_session_cuda.sh" \
  "$ROOT/scripts/launch_session_cpu.sh" \
  "$ROOT/scripts/launch_session_cuda.sh" \
  "$ROOT/scripts/launch_session_desktop.sh" \
  "$ROOT/scripts/run_daemon_cuda.sh" \
  "$ROOT/scripts/vosk_voice_worker.py" 2>/dev/null || true

mkdir -p "$PREFIX/bin"
install -m 755 "$ROOT/target/release/gesture-os-daemon" "$PREFIX/bin/"
install -m 755 "$ROOT/target/release/gesture-os-session" "$PREFIX/bin/"

UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
mkdir -p "$UNIT_DIR"
sed "s|%h/gesture-os-control-rs|$ROOT|g" \
  "$ROOT/deploy/gesture-os-control.service" >"$UNIT_DIR/gesture-os-control.service"
systemctl --user daemon-reload 2>/dev/null || true

mkdir -p "$APPS_DIR" "$DESKTOP_DIR"
# Remove old single icon name if present
rm -f "$DESKTOP_DIR/gesture-os-control.desktop" "$APPS_DIR/gesture-os-control.desktop"

echo "==> desktop icons:"
install_desktop "$ROOT/deploy/gesture-os-control-cuda.desktop" "gesture-os-control-cuda.desktop"
install_desktop "$ROOT/deploy/gesture-os-control-cpu.desktop" "gesture-os-control-cpu.desktop"

echo "==> installed to $PREFIX/bin"
echo
echo "Click on Desktop:"
echo "  Gesture OS (CUDA)  → GPU"
echo "  Gesture OS (CPU)   → CPU"
echo "Stop: Ctrl+C in the terminal that opens"
echo
echo "Or from a shell:"
echo "  $ROOT/scripts/launch_session_cuda.sh"
echo "  $ROOT/scripts/launch_session_cpu.sh"
echo
echo "Voice daemon is DISABLED (opt-in: $ROOT/scripts/run_daemon_cuda.sh)"
