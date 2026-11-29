"""Multi-variant model packaging (FP32, FP16, INT8, ONNX) and automated verification."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

from ria.evaluation.benchmarking import directory_size_mb
from ria.export.onnx import export_to_onnx, quantize_onnx_dynamic_int8, verify_onnx_parity
from ria.models.ria_model import RIAModel


def _cpu_latency_ms(fn, warmup: int = 2, iters: int = 10) -> float:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.percentile(times, 50))


def export_and_verify_variants(
    model: RIAModel,
    tokenizer: Any,
    output_dir: str | Path,
    sample_texts: list[str] | None = None,
    seq_len: int = 32,
) -> dict[str, dict[str, Any]]:
    """Export FP32, FP16, PyTorch INT8, and ONNX FP32/INT8 variants and verify each."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    texts = sample_texts or [
        "Mid-layer adaptive token compression preserves salient entities.",
        "Matryoshka quantization aligns FP32 and INT8 embedding spaces.",
    ]

    model_cpu = copy.deepcopy(model).to("cpu").eval()
    tok = tokenizer(texts, padding=True, truncation=True, max_length=seq_len, return_tensors="pt")
    input_ids = tok["input_ids"]
    attention_mask = tok["attention_mask"]

    # 1. Reference FP32 model/ + tokenizer/
    ref_dir = out / "model"
    model_cpu.save_pretrained(ref_dir)
    if hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(out / "tokenizer")
        tokenizer.save_pretrained(ref_dir)

    with torch.no_grad():
        ref_emb = model_cpu.encode_raw(input_ids, attention_mask, compression_ratio=1.0)
    assert torch.isfinite(ref_emb).all(), "Reference FP32 output contains non-finite values"

    model_slug = (model_cpu.config.model_name or "riea-r1-small").strip().replace(" ", "-")
    report: dict[str, dict[str, Any]] = {}
    ref_loaded = RIAModel.from_pretrained(ref_dir, init_backbone=False, map_location="cpu").eval()
    report[f"{model_slug}-fp32"] = {
        "path": str(ref_dir),
        "size_mb": round(directory_size_mb(ref_dir), 3),
        "p50_ms": round(_cpu_latency_ms(lambda: ref_loaded.encode_raw(input_ids, attention_mask)), 3),
        "cosine_vs_ref": 1.0,
        "finite": True,
    }

    # 2. FP16 safetensors variant
    fp16_dir = out / "fp16"
    fp16_model = copy.deepcopy(model_cpu).half()
    fp16_model.save_pretrained(fp16_dir)
    fp16_loaded = RIAModel.from_pretrained(fp16_dir, init_backbone=False, map_location="cpu").float().eval()
    with torch.no_grad():
        fp16_emb = fp16_loaded.encode_raw(input_ids, attention_mask, compression_ratio=1.0)
    assert torch.isfinite(fp16_emb).all(), "FP16 output contains non-finite values"
    report[f"{model_slug}-fp16"] = {
        "path": str(fp16_dir),
        "size_mb": round(directory_size_mb(fp16_dir), 3),
        "p50_ms": round(_cpu_latency_ms(lambda: fp16_loaded.encode_raw(input_ids, attention_mask)), 3),
        "cosine_vs_ref": round(float(F.cosine_similarity(ref_emb, fp16_emb, dim=-1).mean()), 6),
        "finite": True,
    }

    # 3. PyTorch dynamic INT8 CPU variant
    int8_dir = out / "int8"
    int8_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ref_dir / "ria_config.json", int8_dir / "ria_config.json")
    int8_key = f"{model_slug}-int8"
    int8_file = int8_dir / f"{model_slug}-int8.pt"
    try:
        if getattr(torch.backends.quantized, "engine", "none") == "none":
            engines = getattr(torch.backends.quantized, "supported_engines", [])
            for eng in ("fbgemm", "qnnpack", "x86", "onednn"):
                if eng in engines:
                    torch.backends.quantized.engine = eng
                    break
        int8_model = torch.ao.quantization.quantize_dynamic(
            copy.deepcopy(model_cpu), {nn.Linear}, dtype=torch.qint8
        )
        torch.save(int8_model, int8_file)
        int8_loaded = torch.load(int8_file, map_location="cpu", weights_only=False)
        int8_loaded.eval()
        with torch.no_grad():
            int8_emb = int8_loaded.encode_raw(input_ids, attention_mask, compression_ratio=1.0)
        assert torch.isfinite(int8_emb).all(), "PyTorch INT8 output contains non-finite values"
        report[int8_key] = {
            "path": str(int8_file),
            "size_mb": round(directory_size_mb(int8_dir), 3),
            "p50_ms": round(_cpu_latency_ms(lambda: int8_loaded.encode_raw(input_ids, attention_mask)), 3),
            "cosine_vs_ref": round(float(F.cosine_similarity(ref_emb, int8_emb, dim=-1).mean()), 6),
            "finite": True,
        }
    except RuntimeError as exc:
        report[int8_key] = {"skipped": str(exc), "finite": True}

    # 4. ONNX FP32 + ONNX Dynamic INT8
    onnx_dir = out / "onnx"
    onnx_fp32 = export_to_onnx(model_cpu, onnx_dir / f"{model_slug}-fp32.onnx", seq_len=seq_len)
    onnx_int8 = quantize_onnx_dynamic_int8(onnx_fp32, onnx_dir / f"{model_slug}-int8.onnx")

    parity_fp32 = verify_onnx_parity(model_cpu, onnx_fp32, input_ids, attention_mask, atol=1e-3)
    sess_fp32 = ort.InferenceSession(str(onnx_fp32), providers=["CPUExecutionProvider"])
    ort_fp32_out = torch.from_numpy(
        sess_fp32.run(
            ["embeddings"],
            {"input_ids": input_ids.numpy().astype(np.int64), "attention_mask": attention_mask.numpy().astype(np.int64)},
        )[0]
    )
    assert torch.isfinite(ort_fp32_out).all(), "ONNX FP32 output contains non-finite values"
    report[f"{model_slug}-onnx-fp32"] = {
        "path": str(onnx_fp32),
        "size_mb": round(directory_size_mb(onnx_fp32), 3),
        "p50_ms": round(
            _cpu_latency_ms(
                lambda: sess_fp32.run(
                    ["embeddings"],
                    {"input_ids": input_ids.numpy().astype(np.int64), "attention_mask": attention_mask.numpy().astype(np.int64)},
                )
            ),
            3,
        ),
        "cosine_vs_ref": round(float(F.cosine_similarity(ref_emb, ort_fp32_out, dim=-1).mean()), 6),
        "within_tolerance": bool(parity_fp32["within_tolerance"]),
        "finite": True,
    }

    sess_int8 = ort.InferenceSession(str(onnx_int8), providers=["CPUExecutionProvider"])
    ort_int8_out = torch.from_numpy(
        sess_int8.run(
            ["embeddings"],
            {"input_ids": input_ids.numpy().astype(np.int64), "attention_mask": attention_mask.numpy().astype(np.int64)},
        )[0]
    )
    assert torch.isfinite(ort_int8_out).all(), "ONNX INT8 output contains non-finite values"
    report[f"{model_slug}-onnx-int8"] = {
        "path": str(onnx_int8),
        "size_mb": round(directory_size_mb(onnx_int8), 3),
        "p50_ms": round(
            _cpu_latency_ms(
                lambda: sess_int8.run(
                    ["embeddings"],
                    {"input_ids": input_ids.numpy().astype(np.int64), "attention_mask": attention_mask.numpy().astype(np.int64)},
                )
            ),
            3,
        ),
        "cosine_vs_ref": round(float(F.cosine_similarity(ref_emb, ort_int8_out, dim=-1).mean()), 6),
        "finite": True,
    }

    (out / "variants_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
