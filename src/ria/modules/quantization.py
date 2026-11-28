"""Quantization-Aware Training (QAT) modules with Straight-Through Estimators.

Implements decoupled INT8 scalar quantization (with per-vector absmax scaling)
and 1-bit sign binary quantization so their distinct optimization dynamics can
be evaluated independently.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return torch.round(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output


class _SignSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        # Map 0 -> +1 so binary vectors never contain 0
        out = torch.sign(x)
        return torch.where(out == 0, torch.ones_like(out), out)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        # Bounded hardtanh STE gradient in [-1, 1]
        mask = (x.abs() <= 1.0).to(grad_output.dtype)
        return grad_output * mask


def quantize_int8_ste(embeddings: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Per-vector absmax INT8 fake quantization with STE.

    Uses full [-127, 127] dynamic range even on L2-normalized high-dim vectors.
    """
    absmax = embeddings.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    scale = absmax / 127.0
    scaled = torch.clamp(embeddings / scale, -127.0, 127.0)
    q = _RoundSTE.apply(scaled) * scale
    return F.normalize(q, p=2, dim=-1)


def quantize_binary_ste(embeddings: torch.Tensor) -> torch.Tensor:
    """1-bit sign quantization with bounded STE, scaled by 1/sqrt(D) for unit norm."""
    signed = _SignSTE.apply(embeddings)
    dim = embeddings.size(-1)
    return signed / math.sqrt(dim)


def pack_binary_embeddings(embeddings: torch.Tensor) -> torch.Tensor:
    """Pack float embeddings into uint8 bit-packed binary vectors (8 dims/byte)."""
    if embeddings.size(-1) % 8 != 0:
        raise ValueError("Embedding dimension must be divisible by 8 for bit-packing")
    bits = (embeddings >= 0).to(torch.uint8)
    bits = bits.view(*embeddings.shape[:-1], -1, 8)
    weights = (1 << torch.arange(7, -1, -1, device=embeddings.device, dtype=torch.uint8))
    return (bits * weights).sum(dim=-1).to(torch.uint8)


def quantize_int8_storage(embeddings: torch.Tensor, eps: float = 1e-8) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize embeddings to true int8 tensor + per-vector float32 scale."""
    absmax = embeddings.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    scale = absmax / 127.0
    q = torch.clamp(torch.round(embeddings / scale), -127, 127).to(torch.int8)
    return q, scale.squeeze(-1)


class QuantizationHead(nn.Module):
    """Applies FP32, INT8-STE, or Binary-STE quantization to embeddings."""

    def forward(self, embeddings: torch.Tensor, precision: str = "fp32") -> torch.Tensor:
        if precision == "fp32":
            return F.normalize(embeddings, p=2, dim=-1)
        if precision == "int8":
            return quantize_int8_ste(embeddings)
        if precision == "binary":
            return quantize_binary_ste(embeddings)
        raise ValueError(f"Unsupported precision: {precision}")
