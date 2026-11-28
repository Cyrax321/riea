"""Zero-overhead Layer-6 Hybrid Lexical (Sparse) Term-Weighting Head."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class LexicalHead(nn.Module):
    """Computes sparse non-negative lexical term weights on pre-compression Layer-6 states."""

    def __init__(
        self,
        hidden_size: int,
        special_token_ids: Sequence[int] = (0, 1, 2),
    ) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, 1)
        self.register_buffer(
            "special_ids",
            torch.tensor(list(special_token_ids), dtype=torch.long),
            persistent=False,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (token_weights [B, L], l1_sparsity_loss scalar)."""
        raw = self.proj(hidden_states).squeeze(-1)  # [B, L]
        weights = F.relu(raw)

        valid = attention_mask > 0
        if self.special_ids.numel() > 0:
            is_special = (input_ids.unsqueeze(-1) == self.special_ids.view(1, 1, -1)).any(dim=-1)
            valid = valid & (~is_special)

        weights = weights * valid.to(weights.dtype)
        # Mean L1 sparsity regularizer over valid tokens (FP32 for AMP stability)
        l1_loss = weights.float().sum() / valid.float().sum().clamp(min=1.0)
        return weights, l1_loss

    @staticmethod
    def aggregate_sparse_dicts(
        input_ids: torch.Tensor,
        token_weights: torch.Tensor,
    ) -> list[dict[int, float]]:
        """Aggregate max weight per unique input_id for each sequence in batch."""
        results: list[dict[int, float]] = []
        ids_list = input_ids.detach().cpu().tolist()
        w_list = token_weights.detach().cpu().tolist()
        for seq_ids, seq_w in zip(ids_list, w_list):
            term_map: dict[int, float] = {}
            for tid, w in zip(seq_ids, seq_w):
                if w > 0.0:
                    prev = term_map.get(tid, 0.0)
                    if w > prev:
                        term_map[tid] = float(w)
            results.append(term_map)
        return results
