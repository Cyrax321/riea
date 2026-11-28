"""Tests for Matryoshka Representation Learning (MRL)."""

import torch

from ria.models.configuration import RIAConfig
from ria.models.ria_model import RIAModel


def test_matryoshka_all_dimensions():
    cfg = RIAConfig.mini_test()
    model = RIAModel(cfg, init_from_pretrained=False).eval()
    input_ids = torch.randint(1, cfg.vocab_size, (3, 20))
    attention_mask = torch.ones((3, 20), dtype=torch.long)

    for dim in cfg.matryoshka_dims:
        out = model(input_ids, attention_mask, output_dim=dim)
        emb = out["embeddings"]
        assert emb.shape == (3, dim)
        norms = torch.norm(emb, p=2, dim=-1)
        assert torch.allclose(norms, torch.ones(3), atol=1e-5)
