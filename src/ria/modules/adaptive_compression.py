"""Mid-Layer Adaptive Token Compression (ML-ATC) with Anchor-Token Residual Routing
and Soft-Merge Residual Absorption (ATRR + SMRA).
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MidLayerAdaptiveTokenCompression(nn.Module):
    """Salience-preserving adaptive token compression placed after layer k.

    Combines:
    1. Learned MLP salience + zero-param Contextual Surprise & Entity-Norm priors (ATRR).
    2. Masked local context blending (fixes padding bleed in avg_pool1d).
    3. Soft-Merge Residual Absorption (SMRA) from dropped tokens into retained anchors.
    """

    def __init__(
        self,
        hidden_size: int,
        salience_hidden_dim: int = 128,
        min_length_threshold: int = 128,
        preserve_first_k: int = 2,
        blend_gamma: float = 0.15,
        surprise_weight: float = 0.25,
        absorption_weight: float = 0.20,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.min_length_threshold = min_length_threshold
        self.preserve_first_k = preserve_first_k
        self.blend_gamma = blend_gamma
        self.surprise_weight = surprise_weight
        self.absorption_weight = absorption_weight

        self.salience_scorer = nn.Sequential(
            nn.Linear(hidden_size, salience_hidden_dim),
            nn.GELU(),
            nn.Linear(salience_hidden_dim, 1),
        )
        # Lightweight projection for Soft-Merge Residual Absorption
        self.absorb_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        nn.init.eye_(self.absorb_proj.weight)

    def compute_salience(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        local_ctx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return hybrid salience scores [B, L] combining learned MLP + contextual surprise."""
        logits = self.salience_scorer(hidden_states).squeeze(-1)  # [B, L]
        valid = attention_mask > 0

        # Anchor-Token Residual Routing (ATRR): contextual surprise + L2 norm prior
        if local_ctx is not None and self.surprise_weight > 0.0:
            surprise = torch.norm(hidden_states - local_ctx, p=2, dim=-1)
            tok_norm = torch.norm(hidden_states, p=2, dim=-1)
            prior = surprise + 0.1 * tok_norm
            # Normalize prior per-sequence over valid tokens for scale stability
            prior_masked = prior.masked_fill(~valid, 0.0)
            denom = prior_masked.amax(dim=-1, keepdim=True).clamp(min=1e-6)
            logits = logits + self.surprise_weight * (prior_masked / denom)

        # Protect prefix tokens (e.g., [BOS]/[CLS] + first token)
        seq_len = hidden_states.size(1)
        k_prefix = min(self.preserve_first_k, seq_len)
        if k_prefix > 0:
            prefix_mask = torch.zeros_like(valid)
            prefix_mask[:, :k_prefix] = True
            logits = logits.masked_fill(prefix_mask & valid, 1e4)

        logits = logits.masked_fill(~valid, -1e9)
        return logits

    def _masked_local_context(
        self, hidden_states: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Compute 3-token local average without bleeding padding zeros into real tokens."""
        mask_f = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        masked_h = hidden_states * mask_f
        num = F.avg_pool1d(masked_h.transpose(1, 2), kernel_size=3, stride=1, padding=1).transpose(1, 2)
        den = F.avg_pool1d(mask_f.transpose(1, 2), kernel_size=3, stride=1, padding=1).transpose(1, 2)
        return num / den.clamp(min=1e-6)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        compression_ratio: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compress [B, L, D] states by `compression_ratio` in (0, 1]."""
        bsz, seq_len, dim = hidden_states.shape
        if position_ids is None:
            position_ids = (
                torch.arange(seq_len, device=hidden_states.device)
                .unsqueeze(0)
                .expand(bsz, seq_len)
            )

        # Identity bypass when compression is disabled or sequence is short
        if compression_ratio >= 1.0 or seq_len <= self.min_length_threshold:
            return hidden_states, attention_mask, position_ids

        if compression_ratio <= 0.0:
            raise ValueError(f"compression_ratio must be in (0, 1], got {compression_ratio}")

        target_len = max(
            min(self.preserve_first_k, seq_len),
            min(seq_len, math.ceil(seq_len * compression_ratio)),
        )
        if target_len >= seq_len:
            return hidden_states, attention_mask, position_ids

        local_ctx = self._masked_local_context(hidden_states, attention_mask) if seq_len >= 3 else None
        salience = self.compute_salience(hidden_states, attention_mask, local_ctx=local_ctx)

        if self.blend_gamma > 0.0 and local_ctx is not None:
            blended_states = hidden_states + self.blend_gamma * local_ctx
        else:
            blended_states = hidden_states

        # Select top-k salient tokens and sort indices to preserve RoPE order
        topk_res = torch.topk(salience, k=target_len, dim=1, sorted=False)
        sorted_indices, _ = torch.sort(topk_res.indices, dim=1)

        # Straight-through soft gating so salience_scorer receives gradients
        gate_weights = torch.sigmoid(salience).unsqueeze(-1)
        gated_states = blended_states * (1.0 + 0.1 * (gate_weights - gate_weights.detach()))

        gather_idx = sorted_indices.unsqueeze(-1).expand(-1, -1, dim)
        compressed_states = torch.gather(gated_states, dim=1, index=gather_idx)
        compressed_mask = torch.gather(attention_mask, dim=1, index=sorted_indices)
        compressed_pos = torch.gather(position_ids, dim=1, index=sorted_indices)

        # Soft-Merge Residual Absorption (SMRA): absorb dropped valid tokens into retained anchors
        if self.absorption_weight > 0.0 and target_len < seq_len:
            keep_mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=hidden_states.device)
            keep_mask.scatter_(1, sorted_indices, True)
            drop_valid = (~keep_mask) & (attention_mask > 0)  # [B, L]
            if drop_valid.any():
                attn_logits = torch.bmm(
                    compressed_states, hidden_states.transpose(1, 2)
                ) / math.sqrt(dim)  # [B, L', L]
                attn_logits = attn_logits.masked_fill(~drop_valid.unsqueeze(1), -1e9)
                attn_probs = F.softmax(attn_logits, dim=-1)
                # Zero out rows where no valid dropped tokens exist for that batch item
                has_dropped = drop_valid.any(dim=1, keepdim=True).unsqueeze(-1).to(hidden_states.dtype)
                absorbed = torch.bmm(attn_probs, self.absorb_proj(hidden_states)) * has_dropped
                compressed_states = compressed_states + self.absorption_weight * absorbed

        return compressed_states, compressed_mask, compressed_pos
