"""Export a RIA checkpoint to Hugging Face format and ONNX (FP32 + INT8)."""

from __future__ import annotations

import argparse
from pathlib import Path

from ria.export.huggingface import prepare_huggingface_repo
from ria.export.onnx import export_to_onnx, quantize_onnx_dynamic_int8
from ria.models.ria_model import RIAModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Export RIA model.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default="artifacts/export")
    args = parser.parse_args()

    model = RIAModel.from_pretrained(args.checkpoint)
    out = Path(args.output_dir)
    prepare_huggingface_repo(model, out / "hf")
    fp32 = export_to_onnx(model, out / "onnx" / "model.onnx")
    int8 = quantize_onnx_dynamic_int8(fp32, out / "onnx" / "model_int8.onnx")
    print(f"Exported HF repo -> {out / 'hf'}, ONNX FP32 -> {fp32}, ONNX INT8 -> {int8}")


if __name__ == "__main__":
    main()
