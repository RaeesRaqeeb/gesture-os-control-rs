#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PREFIX="${PREFIX:-$HOME/.local}"

echo "==> building release binaries"
cargo build --release -p gesture-os-daemon --manifest-path "$ROOT/Cargo.toml"

mkdir -p "$PREFIX/bin"
install -m 755 "$ROOT/target/release/gesture-os-daemon" "$PREFIX/bin/"
install -m 755 "$ROOT/target/release/gesture-os-session" "$PREFIX/bin/"

UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
mkdir -p "$UNIT_DIR"
install -m 644 "$ROOT/deploy/gesture-os-control.service" "$UNIT_DIR/"

echo "==> installed to $PREFIX/bin"
echo "Linux permissions reminder:"
echo "  - add user to 'input' group OR ACL on /dev/uinput (see README)"
echo "  - camera: member of 'video' group"
echo "  - mic: PipeWire/Pulse access for voice (when Vosk backend is enabled)"
echo
echo "Enable user service:"
echo "  systemctl --user daemon-reload"
echo "  systemctl --user enable --now gesture-os-control.service"
