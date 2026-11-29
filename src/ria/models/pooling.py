"""Sequence pooling utilities including Multi-Scale Salience-Weighted Pooling (MS-SWP)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SequencePooling(nn.Module):
    """Pools token-level hidden states into fixed-dimensional embeddings.

    Supports:
    - 'mean': masked mean pooling
    - 'cls': first-token pooling
    - 'last': last valid token pooling
    - 'salience_hybrid': gated blend of masked mean + learned attention-weighted pooling (MS-SWP)
    """

    def __init__(self, mode: str = "mean", hidden_size: int | None = None) -> None:
        super().__init__()
        if mode not in {"mean", "cls", "last", "salience_hybrid"}:
            raise ValueError(f"Unsupported pooling mode: {mode}")
        self.mode = mode
        if mode == "salience_hybrid":
            if hidden_size is None:
                raise ValueError("hidden_size is required for salience_hybrid pooling")
            self.attn_scorer = nn.Linear(hidden_size, 1)
            # Initialize gate near sigmoid(-1.38) ~= 0.20 for stable pretrained start
            self.mix_gate = nn.Parameter(torch.tensor(-1.38))

    def _mean_pool(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).float()
        summed = (hidden_states.float() * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-6)
        return (summed / counts).to(dtype=hidden_states.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Pool [B, L, D] hidden states using [B, L] binary attention_mask."""
        if self.mode == "cls":
            return hidden_states[:, 0, :]

        if self.mode == "last":
            lengths = attention_mask.long().sum(dim=1).clamp(min=1) - 1
            batch_idx = torch.arange(hidden_states.size(0), device=hidden_states.device)
            return hidden_states[batch_idx, lengths, :]

        if self.mode == "salience_hybrid":
            mean_vec = self._mean_pool(hidden_states, attention_mask)
            scores = self.attn_scorer(hidden_states).squeeze(-1).float()
            scores = scores.masked_fill(attention_mask <= 0, -1e9)
            weights = F.softmax(scores, dim=-1).to(dtype=hidden_states.dtype).unsqueeze(-1)
            salience_vec = (hidden_states * weights).sum(dim=1)
            g = torch.sigmoid(self.mix_gate).to(dtype=hidden_states.dtype)
            return (1.0 - g) * mean_vec + g * salience_vec

        return self._mean_pool(hidden_states, attention_mask)
