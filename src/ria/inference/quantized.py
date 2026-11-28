"""Post-encoding quantization utilities for INT8 and 1-bit Binary storage."""

from __future__ import annotations

import torch

from ria.modules.quantization import pack_binary_embeddings, quantize_int8_storage


def to_int8(embeddings: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert float embeddings to (int8_tensor, float32_scales)."""
    return quantize_int8_storage(embeddings)


def from_int8(q_embeddings: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dequantize int8 embeddings back to normalized float32."""
    deq = q_embeddings.to(torch.float32) * scales.unsqueeze(-1)
    return torch.nn.functional.normalize(deq, p=2, dim=-1)


def to_packed_binary(embeddings: torch.Tensor) -> torch.Tensor:
    """Convert float embeddings to uint8 bit-packed binary vectors."""
    return pack_binary_embeddings(embeddings)
