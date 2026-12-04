#!/usr/bin/env python3
"""Best-effort hint printer for TFLite → ONNX conversion (no silent failure)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def main() -> int:
    tflite = MODELS / "hand_landmarker_lite.tflite"
    if not tflite.is_file():
        print("no extracted TFLite yet; re-run download_model.sh")
        return 0
    print(
        "TFLite present. Suggested conversion (on a machine with tf2onnx):\n"
        f"  python -m tf2onnx.convert --tflite {tflite} "
        f"--output {MODELS / 'hand_landmarker_lite_fp32.onnx'} --opset 17\n"
        f"  python scripts/quantize_onnx.py --input {MODELS / 'hand_landmarker_lite_fp32.onnx'} "
        f"--output {MODELS / 'hand_landmarker_lite.onnx'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
