"""ONNX export, dynamic INT8 quantization, and numerical parity verification."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from ria.models.ria_model import RIAModel


class _ONNXExportWrapper(nn.Module):
    """Exports RIAModel forward pass cleanly to ONNX at a fixed compression ratio."""

    def __init__(self, model: RIAModel, compression_ratio: float = 1.0) -> None:
        super().__init__()
        self.model = model
        self.compression_ratio = compression_ratio

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model.encode_raw(
            input_ids=input_ids,
            attention_mask=attention_mask,
            compression_ratio=self.compression_ratio,
        )


def export_to_onnx(
    model: RIAModel,
    output_path: str | Path,
    seq_len: int = 32,
    opset_version: int = 17,
    compression_ratio: float = 1.0,
) -> Path:
    """Export RIAModel to an ONNX graph with dynamic batch and sequence axes."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    model_eval = model.to("cpu").eval()
    wrapper = _ONNXExportWrapper(model_eval, compression_ratio=compression_ratio)

    dummy_ids = torch.ones((1, seq_len), dtype=torch.long)
    dummy_mask = torch.ones((1, seq_len), dtype=torch.long)

    torch.onnx.export(
        wrapper,
        (dummy_ids, dummy_mask),
        str(out),
        input_names=["input_ids", "attention_mask"],
        output_names=["embeddings"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "embeddings": {0: "batch_size"},
        },
        opset_version=opset_version,
        do_constant_folding=True,
        dynamo=False,
    )
    return out


def quantize_onnx_dynamic_int8(
    onnx_fp32_path: str | Path,
    onnx_int8_path: str | Path,
) -> Path:
    """Apply ONNX Runtime dynamic INT8 weight quantization."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out = Path(onnx_int8_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(onnx_fp32_path),
        model_output=str(out),
        weight_type=QuantType.QInt8,
    )
    return out


def verify_onnx_parity(
    model: RIAModel,
    onnx_path: str | Path,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    atol: float = 1e-3,
    compression_ratio: float = 1.0,
) -> dict[str, float | bool]:
    """Verify ONNX Runtime output matches PyTorch within `atol`."""
    model.to("cpu").eval()
    with torch.no_grad():
        pt_out = model.encode_raw(
            input_ids, attention_mask, compression_ratio=compression_ratio
        ).numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(
        ["embeddings"],
        {
            "input_ids": input_ids.numpy().astype(np.int64),
            "attention_mask": attention_mask.numpy().astype(np.int64),
        },
    )[0]

    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    mean_diff = float(np.mean(np.abs(pt_out - ort_out)))
    return {
        "max_abs_diff": max_diff,
        "mean_abs_diff": mean_diff,
        "within_tolerance": max_diff <= atol,
    }
