"""Tests for INT8 and Binary STE Quantization-Aware Training."""

import math
import torch

from ria.losses.quantization_loss import MatryoshkaQATLoss
from ria.modules.quantization import (
    pack_binary_embeddings,
    quantize_binary_ste,
    quantize_int8_ste,
    quantize_int8_storage,
)


def test_int8_and_binary_ste_and_storage():
    x = torch.nn.functional.normalize(torch.randn(4, 64), p=2, dim=-1).requires_grad_(True)

    q_i8 = quantize_int8_ste(x)
    assert q_i8.shape == (4, 64)
    assert torch.allclose(torch.norm(q_i8, p=2, dim=-1), torch.ones(4), atol=1e-5)

    q_bin = quantize_binary_ste(x)
    assert q_bin.shape == (4, 64)
    expected_val = 1.0 / math.sqrt(64)
    assert torch.allclose(q_bin.abs(), torch.full_like(q_bin, expected_val), atol=1e-5)

    packed = pack_binary_embeddings(x.detach())
    assert packed.dtype == torch.uint8
    assert packed.shape == (4, 8)

    i8_vals, scales = quantize_int8_storage(x.detach())
    assert i8_vals.dtype == torch.int8
    assert scales.shape == (4,)

    loss_fn = MatryoshkaQATLoss(dims=(64, 32, 16), weights=(1.0, 0.8, 0.6), decorr_weight=0.05)
    p = torch.nn.functional.normalize(torch.randn(4, 64), p=2, dim=-1)
    loss, metrics = loss_fn(x, p)
    assert torch.isfinite(loss)
    assert "int8_64" in metrics and "bin_64" in metrics and "decorr" in metrics
    loss.backward()
    assert x.grad is not None
