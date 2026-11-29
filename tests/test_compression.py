"""Tests for Mid-Layer Adaptive Token Compression (ML-ATC) and LexicalHead."""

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
    for idx in (0, 2):
        g = ml_atc.salience_scorer[idx].weight.grad
        assert g is not None
        assert g.abs().sum().item() > 0.0


def test_end_to_end_atrr_gradients_and_lexical_head():
    cfg = RIAConfig.mini_test()
    model = RIAModel(cfg, init_from_pretrained=False)
    input_ids = torch.randint(3, cfg.vocab_size, (2, 40))
    # Place special tokens (0, 1, 2) and padding at the end
    input_ids[:, 0] = 1
    input_ids[:, -1] = 2
    attention_mask = torch.ones((2, 40), dtype=torch.long)
    attention_mask[1, 32:] = 0
    input_ids[1, 32:] = 0

    out_comp = model(
        input_ids, attention_mask, compression_ratio=0.5, return_lexical=True
    )
    assert out_comp["embeddings"].shape == (2, cfg.hidden_size)
    tok_w = out_comp["lexical_token_weights"]
    assert tok_w.shape == (2, 40)
    # Special tokens and padding must be masked to zero
    assert torch.all(tok_w[:, 0] == 0.0)
    assert torch.all(tok_w[:, -1] == 0.0)
    assert torch.all(tok_w[1, 32:] == 0.0)
    assert isinstance(out_comp["lexical_weights"], list)
    assert len(out_comp["lexical_weights"]) == 2

    loss = out_comp["embeddings"].sum() + 1e-4 * out_comp["lexical_l1_loss"]
    loss.backward()

    # Verify ATRR MLP receives non-zero gradients at compression_ratio=0.5
    g0 = model.encoder.ml_atc.salience_scorer[0].weight.grad
    g2 = model.encoder.ml_atc.salience_scorer[2].weight.grad
    assert g0 is not None and g0.abs().sum().item() > 0.0
    assert g2 is not None and g2.abs().sum().item() > 0.0


def test_lexical_infonce_non_collapse():
    from ria.losses.contrastive import LexicalInfoNCELoss
    from ria.modules.lexical import LexicalHead

    torch.manual_seed(0)
    head = LexicalHead(hidden_size=32, special_token_ids=(0, 1, 2))
    loss_fn = LexicalInfoNCELoss(temperature=0.2)
    opt = torch.optim.SGD(head.parameters(), lr=0.1)

    q_ids = torch.tensor([[1, 10, 11, 2], [1, 20, 21, 2]])
    p_ids = torch.tensor([[1, 10, 12, 2], [1, 20, 22, 2]])
    mask = torch.ones_like(q_ids)

    # Distinct hidden states for topic 10 vs topic 20
    h_q = torch.randn(2, 4, 32)
    h_p = h_q.clone()

    initial_loss = None
    for _ in range(5):
        opt.zero_grad()
        qw, ql1 = head(h_q, q_ids, mask)
        pw, pl1 = head(h_p, p_ids, mask)
        loss = loss_fn(q_ids, qw, p_ids, pw) + 1e-4 * 0.5 * (ql1 + pl1)
        if initial_loss is None:
            initial_loss = loss.item()
        loss.backward()
        assert head.proj.weight.grad is not None
        assert head.proj.weight.grad.abs().sum().item() > 0.0
        opt.step()

    with torch.no_grad():
        qw, ql1 = head(h_q, q_ids, mask)
        pw, pl1 = head(h_p, p_ids, mask)
        final_loss = (loss_fn(q_ids, qw, p_ids, pw) + 1e-4 * 0.5 * (ql1 + pl1)).item()
        # Matched tokens must have positive non-collapsed lexical weights
        assert qw[:, 1].sum().item() > 0.0
        assert final_loss < initial_loss


def test_fp16_pooling_and_compression_no_overflow():
    from ria.models.pooling import SequencePooling

    pool = SequencePooling(mode="salience_hybrid", hidden_size=32).half()
    comp = MidLayerAdaptiveTokenCompression(hidden_size=32, salience_hidden_dim=16, min_length_threshold=8).half()
    x = torch.randn(2, 16, 32, dtype=torch.float16)
    mask = torch.ones(2, 16, dtype=torch.long)
    mask[:, 12:] = 0

    pooled = pool(x, mask)
    assert torch.isfinite(pooled).all()

    out_x, _, _ = comp(x, mask, compression_ratio=0.5)
    assert torch.isfinite(out_x).all()
