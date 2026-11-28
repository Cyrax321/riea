"""Projection heads for RIA embeddings."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class EmbeddingProjection(nn.Module):
    """Residual-friendly linear + LayerNorm projection head for semantic embeddings."""

    def __init__(self, in_dim: int, out_dim: int, normalize: bool = True) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.normalize = normalize
        self.linear = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        if in_dim == out_dim:
            nn.init.eye_(self.linear.weight)
            nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.norm(self.linear(x))
        if self.in_dim == self.out_dim:
            out = out + x
        if self.normalize:
            out = F.normalize(out, p=2, dim=-1)
        return out
