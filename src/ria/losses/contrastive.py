"""Contrastive retrieval losses (Dense InfoNCE and Sparse Lexical InfoNCE)."""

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
        """Compute InfoNCE loss in FP32 for AMP stability."""
        q = F.normalize(queries.float(), p=2, dim=-1)
        p = F.normalize(positives.float(), p=2, dim=-1)

        in_batch_logits = torch.matmul(q, p.T) / self.temperature
        labels = torch.arange(q.size(0), device=q.device, dtype=torch.long)

        if negatives is not None:
            if negatives.dim() == 3:
                n = F.normalize(negatives.float(), p=2, dim=-1)
                hard_logits = torch.bmm(q.unsqueeze(1), n.transpose(1, 2)).squeeze(1) / self.temperature
                logits = torch.cat([in_batch_logits, hard_logits], dim=1)
            elif negatives.dim() == 2:
                n = F.normalize(negatives.float(), p=2, dim=-1)
                hard_logits = torch.matmul(q, n.T) / self.temperature
                logits = torch.cat([in_batch_logits, hard_logits], dim=1)
            else:
                raise ValueError(f"Expected 2D or 3D negatives, got shape {negatives.shape}")
        else:
            logits = in_batch_logits

        return F.cross_entropy(logits.float(), labels)


class LexicalInfoNCELoss(nn.Module):
    """In-batch Sparse Lexical InfoNCE loss over active batch vocabulary.

    Avoids allocating a dense [B, vocab_size] matrix by scattering token weights
    only into the unique input_ids present in the current batch.
    """

    def __init__(self, temperature: float = 0.2) -> None:
        super().__init__()
        self.temperature = temperature

    @staticmethod
    def _scatter_sparse_batch(
        input_ids: torch.Tensor,
        token_weights: torch.Tensor,
        vocab_map_size: int,
        inv_indices: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        dense = token_weights.new_zeros((bsz, vocab_map_size), dtype=torch.float32)
        dense.scatter_add_(1, inv_indices.view(bsz, seq_len), token_weights.float())
        return dense

    def forward(
        self,
        query_ids: torch.Tensor,
        query_weights: torch.Tensor,
        pos_ids: torch.Tensor,
        pos_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Compute exact token-overlap similarity S_lex(q, d) and InfoNCE in FP32."""
        all_ids = torch.cat([query_ids.reshape(-1), pos_ids.reshape(-1)], dim=0)
        _, inv = torch.unique(all_ids, sorted=False, return_inverse=True)
        v_batch = int(inv.max().item()) + 1 if inv.numel() > 0 else 1

        q_n = query_ids.numel()
        q_inv = inv[:q_n]
        p_inv = inv[q_n:]

        q_sparse = self._scatter_sparse_batch(query_ids, query_weights, v_batch, q_inv)
        p_sparse = self._scatter_sparse_batch(pos_ids, pos_weights, v_batch, p_inv)

        sim_matrix = torch.matmul(q_sparse, p_sparse.T) / self.temperature
        labels = torch.arange(query_ids.size(0), device=query_ids.device, dtype=torch.long)
        return F.cross_entropy(sim_matrix, labels)
