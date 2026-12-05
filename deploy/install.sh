#!/usr/bin/env bash
# Install binaries + a clickable desktop/app launcher (no always-on voice mic).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PREFIX="${PREFIX:-$HOME/.local}"
DESKTOP_DIR="${XDG_DESKTOP_DIR:-$HOME/Desktop}"
APPS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"

echo "==> stopping voice systemd unit if present (mic daemon not used by default)"
systemctl --user stop gesture-os-control.service 2>/dev/null || true
systemctl --user disable gesture-os-control.service 2>/dev/null || true

echo "==> building release binaries (ort-cuda)"
. "$HOME/.cargo/env" 2>/dev/null || true
cargo build --release -p gesture-os-daemon --features ort-cuda --manifest-path "$ROOT/Cargo.toml"

echo "==> ensuring CUDA helper libs"
"$ROOT/scripts/setup_ort_cuda_libs.sh" || true
chmod +x \
  "$ROOT/scripts/run_session_cuda.sh" \
  "$ROOT/scripts/launch_session_desktop.sh" \
  "$ROOT/scripts/run_daemon_cuda.sh" \
  "$ROOT/scripts/vosk_voice_worker.py" 2>/dev/null || true

mkdir -p "$PREFIX/bin"
install -m 755 "$ROOT/target/release/gesture-os-daemon" "$PREFIX/bin/"
install -m 755 "$ROOT/target/release/gesture-os-session" "$PREFIX/bin/"

# Optional: keep unit file available but disabled (voice is opt-in).
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
mkdir -p "$UNIT_DIR"
sed "s|%h/gesture-os-control-rs|$ROOT|g" \
  "$ROOT/deploy/gesture-os-control.service" >"$UNIT_DIR/gesture-os-control.service"
systemctl --user daemon-reload 2>/dev/null || true

# Desktop + app-menu launcher
mkdir -p "$APPS_DIR" "$DESKTOP_DIR"
DESKTOP_FILE="gesture-os-control.desktop"
sed "s|PLACEHOLDER_ROOT|$ROOT|g" \
  "$ROOT/deploy/gesture-os-control.desktop" >"$APPS_DIR/$DESKTOP_FILE"
install -m 755 "$APPS_DIR/$DESKTOP_FILE" "$DESKTOP_DIR/$DESKTOP_FILE"
# Mark trusted for GNOME “Allow Launching”
gio set "$DESKTOP_DIR/$DESKTOP_FILE" metadata::trusted true 2>/dev/null || true
chmod +x "$DESKTOP_DIR/$DESKTOP_FILE"

echo "==> installed to $PREFIX/bin"
echo "==> desktop icon: $DESKTOP_DIR/$DESKTOP_FILE"
echo "==> app menu:     $APPS_DIR/$DESKTOP_FILE"
echo
echo "Linux permissions reminder:"
echo "  - add user to 'input' group OR ACL on /dev/uinput (see README)"
echo "  - camera: member of 'video' group"
echo
echo "Launch:"
echo "  Double-click \"Gesture OS Control\" on the Desktop"
echo "  or: $ROOT/scripts/launch_session_desktop.sh"
echo "  Stop: Ctrl+C in the terminal window that opens"
echo
echo "Voice daemon is DISABLED. Opt-in only:"
echo "  $ROOT/scripts/run_daemon_cuda.sh"
echo "  systemctl --user enable --now gesture-os-control.service"
