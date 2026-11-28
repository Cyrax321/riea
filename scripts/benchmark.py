"""Benchmark CPU latency and peak RSS memory for PyTorch and ONNX Runtime."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from ria.evaluation.benchmarking import benchmark_callable, directory_size_mb
from ria.export.onnx import export_to_onnx, quantize_onnx_dynamic_int8
from ria.models.configuration import RIAConfig
from ria.models.ria_model import RIAModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark RIA CPU latency and RAM.")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument("--output-dir", default="artifacts/bench")
    args = parser.parse_args()

    cfg = RIAConfig.mini_test()
    model = RIAModel(cfg, init_from_pretrained=False).eval()
    out_dir = Path(args.output_dir)
    fp32_onnx = export_to_onnx(model, out_dir / "model_fp32.onnx", seq_len=args.seq_len)
    int8_onnx = quantize_onnx_dynamic_int8(fp32_onnx, out_dir / "model_int8.onnx")

    ids = torch.ones((1, args.seq_len), dtype=torch.long)
    mask = torch.ones((1, args.seq_len), dtype=torch.long)

    with torch.no_grad():
        pt_bench = benchmark_callable(
            lambda: model.encode_raw(ids, mask, compression_ratio=1.0),
            iterations=args.iterations,
        )

    sess_fp32 = ort.InferenceSession(str(fp32_onnx), providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(int8_onnx), providers=["CPUExecutionProvider"])
    ort_inputs = {
        "input_ids": ids.numpy().astype(np.int64),
        "attention_mask": mask.numpy().astype(np.int64),
    }

    ort_fp32_bench = benchmark_callable(
        lambda: sess_fp32.run(["embeddings"], ort_inputs), iterations=args.iterations
    )
    ort_int8_bench = benchmark_callable(
        lambda: sess_int8.run(["embeddings"], ort_inputs), iterations=args.iterations
    )

    report = {
        "pytorch_fp32": pt_bench,
        "onnx_fp32": {**ort_fp32_bench, "size_mb": directory_size_mb(fp32_onnx)},
        "onnx_int8": {**ort_int8_bench, "size_mb": directory_size_mb(int8_onnx)},
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
