"""Tests for Mid-Layer Adaptive Token Compression (ML-ATC)."""

import torch

from ria.models.configuration import RIAConfig
from ria.models.ria_model import RIAModel
from ria.modules.adaptive_compression import MidLayerAdaptiveTokenCompression


def test_ml_atc_bypass_and_compression():
    ml_atc = MidLayerAdaptiveTokenCompression(
        hidden_size=64, salience_hidden_dim=32, min_length_threshold=16, preserve_first_k=2
    )
    x = torch.randn(2, 32, 64, requires_grad=True)
    mask = torch.ones(2, 32, dtype=torch.long)
    mask[1, 24:] = 0

    # Identity bypass at rho=1.0
    out_x, out_m, out_pos = ml_atc(x, mask, compression_ratio=1.0)
    assert out_x.shape == (2, 32, 64)
    assert torch.equal(out_m, mask)

    # Compression at rho=0.5 -> 16 tokens
    c_x, c_m, c_pos = ml_atc(x, mask, compression_ratio=0.5)
    assert c_x.shape == (2, 16, 64)
    assert c_m.shape == (2, 16)
    assert c_pos.shape == (2, 16)
    # Prefix tokens 0 and 1 must always be preserved
    assert torch.equal(c_pos[:, :2], torch.tensor([[0, 1], [0, 1]]))
    # Positions strictly increasing
    assert torch.all(c_pos[:, 1:] > c_pos[:, :-1])

    c_x.sum().backward()
    assert x.grad is not None
    assert ml_atc.salience_scorer[0].weight.grad is not None


def test_end_to_end_model_with_compression():
    cfg = RIAConfig.mini_test()
    model = RIAModel(cfg, init_from_pretrained=False)
    input_ids = torch.randint(1, cfg.vocab_size, (2, 40))
    attention_mask = torch.ones((2, 40), dtype=torch.long)

    out_comp = model(input_ids, attention_mask, compression_ratio=0.5)
    assert out_comp["embeddings"].shape == (2, cfg.hidden_size)
    out_comp["embeddings"].sum().backward()
