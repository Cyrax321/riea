"""Matryoshka Representation Learning (MRL) slicing and projection utilities."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class MatryoshkaHead(nn.Module):
    """Produces nested L2-normalized embedding slices at configured dimensions."""

    def __init__(
        self,
        dims: Sequence[int] = (768, 512, 256, 128),
        weights: Sequence[float] = (1.0, 0.8, 0.6, 0.4),
    ) -> None:
        super().__init__()
        self.dims = sorted([int(d) for d in dims], reverse=True)
        if len(self.dims) != len(weights):
            raise ValueError("dims and weights must have the same length")
        self.weights = list(weights)

    def slice_and_normalize(self, embeddings: torch.Tensor, dim: int | None = None) -> torch.Tensor:
        """Truncate embeddings to `dim` (default: largest) and L2-normalize."""
        target_dim = dim if dim is not None else self.dims[0]
        if target_dim > embeddings.size(-1):
            raise ValueError(
                f"Requested MRL dim {target_dim} exceeds embedding dim {embeddings.size(-1)}"
            )
        return F.normalize(embeddings[..., :target_dim].float(), p=2, dim=-1)

    def forward_all_dims(self, embeddings: torch.Tensor) -> dict[int, torch.Tensor]:
        """Return a mapping {dim: normalized_slice} for all Matryoshka dimensions."""
        return {d: self.slice_and_normalize(embeddings, d) for d in self.dims}
