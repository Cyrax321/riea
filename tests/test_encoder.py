"""Tests for RIAEncoder and RIAModel forward/backward passes."""

import torch

from ria.models.configuration import RIAConfig
from ria.models.ria_model import RIAModel


def test_encoder_forward_and_gradients():
    cfg = RIAConfig.mini_test()
    model = RIAModel(cfg, init_from_pretrained=False)
    input_ids = torch.randint(1, cfg.vocab_size, (2, 24))
    attention_mask = torch.ones((2, 24), dtype=torch.long)
    attention_mask[1, 18:] = 0

    out = model(input_ids, attention_mask, compression_ratio=1.0, return_teacher_proj=True)
    emb = out["embeddings"]
    assert emb.shape == (2, cfg.hidden_size)
    norms = torch.norm(emb, p=2, dim=-1)
    assert torch.allclose(norms, torch.ones(2), atol=1e-5)
    assert out["teacher_projected"].shape == (2, cfg.teacher_dim)

    loss = emb.sum() + out["teacher_projected"].sum()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0
