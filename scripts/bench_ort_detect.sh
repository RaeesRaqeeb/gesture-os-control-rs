#!/usr/bin/env bash
# Offline ORT microbench (no camera): YOLO26 inference on CPU and/or NVIDIA GPU.
#
# Examples:
#   ./scripts/bench_ort_detect.sh                 # CPU + CUDA if GPU present
#   DEVICE=cpu  ./scripts/bench_ort_detect.sh
#   DEVICE=cuda ./scripts/bench_ort_detect.sh      # Quadro T2000 / any CUDA GPU
#   GESTURE_MODEL=models/best.onnx DEVICE=cuda ./scripts/bench_ort_detect.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MODEL="${GESTURE_MODEL:-$ROOT/models/best.onnx}"
if [[ ! -f "$MODEL" ]]; then
  MODEL="$ROOT/models/yolo26_hand_pose_416_4k+_data.onnx"
fi
if [[ ! -f "$MODEL" ]]; then
  echo "missing model — set GESTURE_MODEL or run ./scripts/download_yolo26_hand_pose.sh" >&2
  exit 1
fi

DEVICE="${DEVICE:-auto}"  # auto | cpu | cuda | both
WARMUP="${WARMUP:-5}"
ITERS="${ITERS:-40}"

echo "==> machine snapshot"
echo -n "governor="; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo "?"
echo -n "cur_mhz="; awk '{print int($1/1000)}' /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null || echo "?"
echo -n "max_mhz="; awk '{print int($1/1000)}' /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq 2>/dev/null || echo "?"
free -h | awk '/Mem:/{print "mem_available="$7} /Swap:/{print "swap_used="$3}'
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader 2>/dev/null \
    | awk -F', ' '{print "gpu="$1"  driver="$2"  vram="$3"  cc="$4}' || true
else
  echo "gpu=(none)"
fi
echo "model=$MODEL"
echo "device=$DEVICE  warmup=$WARMUP  iters=$ITERS"

if ! command -v uv >/dev/null 2>&1; then
  echo "install uv for offline ORT bench, or read ms_detect from live ticks" >&2
  exit 1
fi

export MODEL WARMUP ITERS DEVICE
# onnxruntime-gpu[cuda,cudnn] pulls NVIDIA pip libs; preload_dlls() wires LD paths.
uv run --with 'onnxruntime-gpu[cuda,cudnn]' --with numpy python - <<'PY'
import os, time
import numpy as np
import onnxruntime as ort

# CUDA 13 wheels ship libcublas/etc under site-packages/nvidia/... — preload before Session.
try:
    ort.preload_dlls()
except Exception as e:
    print(f"preload_dlls warning: {e}")

model = os.environ["MODEL"]
warmup = int(os.environ.get("WARMUP", "5"))
iters = int(os.environ.get("ITERS", "40"))
device = os.environ.get("DEVICE", "auto").lower()

avail = ort.get_available_providers()
has_cuda = "CUDAExecutionProvider" in avail
print(f"ort={ort.__version__}  available_providers={avail}")

def resolve_modes(device: str):
    if device in ("auto", "both"):
        return (["cpu", "cuda"] if has_cuda else ["cpu"])
    if device == "cpu":
        return ["cpu"]
    if device in ("cuda", "gpu"):
        if not has_cuda:
            raise SystemExit(
                "CUDAExecutionProvider not available — install a CUDA driver / check nvidia-smi"
            )
        return ["cuda"]
    raise SystemExit(f"unknown DEVICE={device!r} (use auto|cpu|cuda|both)")

def providers_for(mode: str):
    if mode == "cuda":
        return [
            ("CUDAExecutionProvider", {"device_id": 0}),
            "CPUExecutionProvider",
        ]
    return ["CPUExecutionProvider"]

def probe_imgsz(session) -> int:
    shape = session.get_inputs()[0].shape
    try:
        return int(shape[2])
    except (TypeError, ValueError, IndexError):
        return 416

def bench(mode: str):
    providers = providers_for(mode)
    s = ort.InferenceSession(model, providers=providers)
    active = s.get_providers()
    if mode == "cuda" and "CUDAExecutionProvider" not in active:
        raise SystemExit(
            "CUDA EP requested but session fell back to "
            f"{active} — missing CUDA/cuDNN libs (try: uv pip install 'onnxruntime-gpu[cuda,cudnn]')"
        )
    name = s.get_inputs()[0].name
    imgsz = probe_imgsz(s)
    x = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)
    for _ in range(warmup):
        s.run(None, {name: x})
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        s.run(None, {name: x})
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    p50 = times[len(times) // 2]
    p90 = times[int(len(times) * 0.9)]
    mean = sum(times) / len(times)
    print(
        f"ort_{mode}_ms  imgsz={imgsz}  providers={active}  "
        f"p50={p50:.1f}  p90={p90:.1f}  mean={mean:.1f}  "
        f"theoretical_max_fps≈{1000.0 / p50:.1f} (inference only)"
    )

for mode in resolve_modes(device):
    bench(mode)
PY
