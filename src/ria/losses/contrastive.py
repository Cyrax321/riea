"""Contrastive retrieval losses (InfoNCE with optional hard negatives)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class InfoNCELoss(nn.Module):
    """Temperature-scaled InfoNCE loss over in-batch and explicit hard negatives."""

    def __init__(self, temperature: float = 0.05) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        queries: torch.Tensor,
        positives: torch.Tensor,
        negatives: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute InfoNCE loss.

        Args:
            queries: [B, D] L2-normalized query embeddings.
            positives: [B, D] L2-normalized positive document embeddings.
            negatives: Optional [B, K, D] or [M, D] hard negative embeddings.
        """
        q = F.normalize(queries, p=2, dim=-1)
        p = F.normalize(positives, p=2, dim=-1)

        # In-batch similarity matrix: [B, B]
        in_batch_logits = torch.matmul(q, p.T) / self.temperature
        labels = torch.arange(q.size(0), device=q.device, dtype=torch.long)

        if negatives is not None:
            if negatives.dim() == 3:
                # Per-query hard negatives [B, K, D]
                n = F.normalize(negatives, p=2, dim=-1)
                hard_logits = torch.bmm(q.unsqueeze(1), n.transpose(1, 2)).squeeze(1) / self.temperature
                logits = torch.cat([in_batch_logits, hard_logits], dim=1)
            elif negatives.dim() == 2:
                # Shared negative pool [M, D]
                n = F.normalize(negatives, p=2, dim=-1)
                hard_logits = torch.matmul(q, n.T) / self.temperature
                logits = torch.cat([in_batch_logits, hard_logits], dim=1)
            else:
                raise ValueError(f"Expected 2D or 3D negatives, got shape {negatives.shape}")
        else:
            logits = in_batch_logits

        return F.cross_entropy(logits, labels)
