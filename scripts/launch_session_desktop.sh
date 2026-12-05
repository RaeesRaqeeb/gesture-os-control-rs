#!/usr/bin/env bash
# Back-compat alias → CUDA click launcher.
exec "$(cd "$(dirname "$0")" && pwd)/launch_session_cuda.sh" "$@"
