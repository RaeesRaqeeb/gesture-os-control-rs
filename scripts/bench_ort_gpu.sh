#!/usr/bin/env bash
# Quadro T2000 / NVIDIA GPU ORT microbench (wrapper around bench_ort_detect.sh).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export DEVICE="${DEVICE:-cuda}"
exec "$ROOT/scripts/bench_ort_detect.sh" "$@"
