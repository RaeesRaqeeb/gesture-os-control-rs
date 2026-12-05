#!/usr/bin/env bash
# Offline ORT-only microbench (no camera): how long is YOLO26 inference on this CPU?
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
. "$HOME/.cargo/env"
cd "$ROOT"

MODEL="${GESTURE_MODEL:-$ROOT/models/yolo26_hand_pose_fp16.onnx}"
if [[ ! -f "$MODEL" ]]; then
  echo "missing $MODEL — run ./scripts/download_yolo26_hand_pose.sh" >&2
  exit 1
fi

echo "==> machine snapshot"
echo -n "governor="; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo "?"
echo -n "cur_mhz="; awk '{print int($1/1000)}' /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null || echo "?"
echo -n "max_mhz="; awk '{print int($1/1000)}' /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq 2>/dev/null || echo "?"
free -h | awk '/Mem:/{print "mem_available="$7} /Swap:/{print "swap_used="$3}'
echo "model=$MODEL"

# Tiny one-off Rust binary via cargo test harness would be heavy; use Python ORT if present,
# else a short cargo example through existing crate.
if command -v uv >/dev/null 2>&1; then
  uv run --with onnxruntime --with numpy python - <<PY
import time, os
import numpy as np
import onnxruntime as ort
model = os.environ.get("MODEL", "$MODEL")
s = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
name = s.get_inputs()[0].name
x = np.random.rand(1,3,640,640).astype(np.float32)
for _ in range(3):
    s.run(None, {name: x})
times=[]
for _ in range(20):
    t0=time.perf_counter()
    s.run(None, {name: x})
    times.append((time.perf_counter()-t0)*1000)
times.sort()
print(f"ort_cpu_ms_p50={times[len(times)//2]:.1f} p90={times[int(len(times)*0.9)]:.1f} mean={sum(times)/len(times):.1f}")
print(f"theoretical_max_fps≈{1000.0/times[len(times)//2]:.1f} (inference only, no camera/gestures)")
PY
else
  echo "install uv for offline ORT bench, or read ms_detect from live ticks" >&2
fi
