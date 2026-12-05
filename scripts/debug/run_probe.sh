#!/usr/bin/env bash
# Wrapper: build gesture-probe if needed, then forward args.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1090
. "$HOME/.cargo/env"

BIN="$ROOT/target/release/gesture-probe"
if [[ ! -x "$BIN" ]]; then
  echo "==> building gesture-probe (release)"
  cargo build -p gesture-os-daemon --release --bin gesture-probe
fi

if [[ $# -eq 0 ]]; then
  exec "$BIN" --help
fi

# Convenience: first arg "image" | "smoke-uinput" | "engine-synthetic"
case "$1" in
  image|smoke-uinput|engine-synthetic)
    exec "$BIN" "$@"
    ;;
  *)
    exec "$BIN" image "$@"
    ;;
esac
