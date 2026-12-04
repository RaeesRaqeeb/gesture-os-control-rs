# Quantized hand landmarker

Production inference targets a **CPU-friendly quantized** hand landmarker, not the Python MediaPipe Tasks wheel.

## Recommended asset (v1)

| Item | Choice |
|------|--------|
| Source | Google MediaPipe **Hand Landmarker** (lite / full) |
| Format for Rust | **ONNX** (INT8 dynamic or static quantization preferred) |
| Runtime | ONNX Runtime via the `ort` crate (`--features ort`) |
| Fallback | TFLite Interpreter (future) if ORT packaging is painful on a distro |

### Why ONNX Runtime first

- Builds cleanly in cloud CI with `ort`’s `download-binaries` feature.
- MediaPipe Tasks `.task` bundles are awkward from pure Rust; converting the embedded TFLite graph once is simpler than linking MediaPipe C++.
- INT8 ONNX keeps laptop CPU latency close to the lite TFLite landmarker used in lab demos.

## Download + convert

```bash
# From repo root
./scripts/download_model.sh
```

The script:

1. Downloads MediaPipe Hand Landmarker lite TFLite (or the Tasks `.task` and extracts the TFLite).
2. Optionally converts to ONNX with `ai-edge-litert` / `tf2onnx` / `onnx` tooling when Python deps are present.
3. Writes `models/hand_landmarker_lite.onnx` (or leaves a clear TODO if conversion tools are missing).

### Manual quantization (when converting yourself)

```bash
# Example — after you have an FP32 ONNX graph:
python scripts/quantize_onnx.py \
  --input models/hand_landmarker_lite_fp32.onnx \
  --output models/hand_landmarker_lite.onnx \
  --per-channel
```

Dynamic INT8 quantization (ONNX Runtime) is enough for landmark regression on CPU; static calibration needs a small RGB hand dataset if you chase maximum accuracy.

## Wire-up

```bash
cargo build -p gesture-os-daemon --features ort --release
export GESTURE_MODEL=models/hand_landmarker_lite.onnx
# camera path still dry-run in cloud; on a Linux desktop with uinput + V4L2:
gesture-os-session --screen 1920x1080
```

Without `--features ort`, the daemon uses **mock landmarks** (`--dry-run`) so CI never downloads multi‑MB blobs.

## Parity note

Python `HandTracker` uses MediaPipe Tasks Hand Landmarker. The Rust ORT path aims for the **same 21 landmarks + handedness**, then the `gesture-engine` crate owns all FSM/gesture parity. Exact numeric landmark noise will differ slightly after quantization; thresholds were copied from Python and can be tuned.
