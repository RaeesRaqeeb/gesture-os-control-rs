#!/usr/bin/env python3
"""Quantize an FP32 hand-landmarker ONNX model to INT8 (dynamic)."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--per-channel", action="store_true")
    args = p.parse_args()

    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError:
        print("Install: pip install onnx onnxruntime")
        return 2

    if not args.input.is_file():
        print(f"missing input model: {args.input}")
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(args.input),
        model_output=str(args.output),
        weight_type=QuantType.QInt8,
        per_channel=args.per_channel,
    )
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
