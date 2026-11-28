"""Optimizer configuration for RIA training."""

from __future__ import annotations

import torch
from torch.optim import AdamW


def build_optimizer(
    model: torch.nn.Module,
    lr: float = 3e-5,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-5,
) -> AdamW:
    """Build AdamW with decoupled weight decay excluding biases and LayerNorms."""
    no_decay = ("bias", "LayerNorm.weight", "norm.weight", "final_norm.weight")
    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(nd in name for nd in no_decay):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return AdamW(groups, lr=lr, betas=betas, eps=eps)
