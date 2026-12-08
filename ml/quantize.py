"""Dynamic int8 quantization of the exported ONNX encoders (onnxruntime.quantization.quantize_dynamic).

Weights are stored as int8 (per-channel), activations are quantized on the fly at run time; no calibration data.
Text model: MatMul/Gemm and the token-embedding Gather are quantized (the 119k x 768 embedding table is ~70 % of
the float32 file). Image model: MatMul/Gemm only (the patch-embedding Conv stays float32).

Usage: python ml/quantize.py [--models-dir models]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT = Path(__file__).resolve().parent.parent

JOBS = [
    ("text_encoder_fp32.onnx", "text_encoder_int8.onnx", ["MatMul", "Gemm", "Gather"]),
    ("image_encoder_fp32.onnx", "image_encoder_int8.onnx", ["MatMul", "Gemm"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default=str(ROOT / "models"))
    args = ap.parse_args()
    d = Path(args.models_dir)
    for src, dst, ops in JOBS:
        quantize_dynamic(str(d / src), str(d / dst), weight_type=QuantType.QInt8, per_channel=True,
                         op_types_to_quantize=ops)
        a, b = (d / src).stat().st_size / 2**20, (d / dst).stat().st_size / 2**20
        print(f"{src} {a:.1f} MiB -> {dst} {b:.1f} MiB ({ops})")


if __name__ == "__main__":
    main()
