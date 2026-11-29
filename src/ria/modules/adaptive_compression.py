"""Mid-Layer Adaptive Token Compression (ML-ATC) with Anchor-Token Residual Routing
and Block-Local Chunked Soft-Merge Residual Absorption (ATRR + SMRA).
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
    1. Continuous salience probabilities s = sigmoid(ATRR(h)) with learnable residual
       gate h_i * (1 + alpha * (s_i - 0.5)) so ATRR receives direct gradients.
    2. Optional detached log1p(lexical_weights) prior from Layer-6 LexicalHead.
    3. Block-local chunked Soft-Merge Residual Absorption (SMRA, block_size=64)
       using a single batched torch.bmm (O(L * B_d) linear scaling, ONNX-compatible).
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
        smra_block_size: int = 64,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.min_length_threshold = min_length_threshold
        self.preserve_first_k = preserve_first_k
        self.blend_gamma = blend_gamma
        self.surprise_weight = surprise_weight
        self.absorption_weight = absorption_weight
        self.smra_block_size = smra_block_size

        self.salience_scorer = nn.Sequential(
            nn.Linear(hidden_size, salience_hidden_dim),
            nn.GELU(),
            nn.Linear(salience_hidden_dim, 1),
        )
        self.salience_alpha = nn.Parameter(torch.tensor(0.1))
        self.lexical_prior_scale = nn.Parameter(torch.tensor(0.25))

        self.absorb_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        nn.init.eye_(self.absorb_proj.weight)

    def compute_salience(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        local_ctx: torch.Tensor | None = None,
        lexical_token_weights: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (selection_logits [B, L], continuous_salience_probs [B, L])."""
        raw_logits = self.salience_scorer(hidden_states).squeeze(-1)
        valid = attention_mask > 0

        if local_ctx is not None and self.surprise_weight > 0.0:
            surprise = torch.norm(hidden_states - local_ctx, p=2, dim=-1)
            tok_norm = torch.norm(hidden_states, p=2, dim=-1)
            prior = surprise + 0.1 * tok_norm
            prior_masked = prior.masked_fill(~valid, 0.0)
            denom = prior_masked.amax(dim=-1, keepdim=True).clamp(min=1e-6)
            raw_logits = raw_logits + self.surprise_weight * (prior_masked / denom)

        if lexical_token_weights is not None:
            lex_prior = torch.log1p(lexical_token_weights.detach().clamp(min=0.0))
            raw_logits = raw_logits + self.lexical_prior_scale * lex_prior

        salience_probs = torch.sigmoid(raw_logits)

        sel_logits = raw_logits
        seq_len = hidden_states.size(1)
        k_prefix = min(self.preserve_first_k, seq_len)
        if k_prefix > 0:
            prefix_mask = torch.zeros_like(valid)
            prefix_mask[:, :k_prefix] = True
            sel_logits = sel_logits.masked_fill(prefix_mask & valid, 1e4)

        sel_logits = sel_logits.float().masked_fill(~valid, -1e9)
        return sel_logits, salience_probs

    def _masked_local_context(
        self, hidden_states: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Compute 3-token local average without bleeding padding zeros into real tokens."""
        mask_f = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        masked_h = hidden_states * mask_f
        num = F.avg_pool1d(masked_h.transpose(1, 2), kernel_size=3, stride=1, padding=1).transpose(1, 2)
        den = F.avg_pool1d(mask_f.transpose(1, 2), kernel_size=3, stride=1, padding=1).transpose(1, 2)
        return num / den.clamp(min=1e-6)

    def _block_local_smra(
        self,
        compressed_states: torch.Tensor,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        salience_probs: torch.Tensor,
        sorted_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Block-local chunked cross-attention absorption via a single batched torch.bmm."""
        bsz, seq_len, dim = hidden_states.shape
        target_len = compressed_states.size(1)
        drop_len = seq_len - target_len
        if drop_len <= 0:
            return compressed_states

        # Identify dropped token indices in sorted order (ONNX-compatible topk + sort)
        keep_mask = torch.zeros((bsz, seq_len), dtype=hidden_states.dtype, device=hidden_states.device)
        keep_mask.scatter_(1, sorted_indices, 1.0)
        drop_indices_raw = torch.topk(1.0 - keep_mask, k=drop_len, dim=1, sorted=False).indices
        drop_indices, _ = torch.sort(drop_indices_raw, dim=1)

        drop_gather = drop_indices.unsqueeze(-1).expand(-1, -1, dim)
        drop_states = torch.gather(hidden_states, dim=1, index=drop_gather)
        drop_proj = self.absorb_proj(drop_states)
        drop_valid = (torch.gather(attention_mask, dim=1, index=drop_indices) > 0).to(
            hidden_states.dtype
        )
        drop_sal = torch.gather(salience_probs, dim=1, index=drop_indices)

        # Partition anchors and dropped tokens into aligned blocks
        b_r = min(self.smra_block_size, target_len)
        num_blocks = math.ceil(target_len / b_r)
        b_d = max(1, math.ceil(drop_len / num_blocks))

        pad_r = num_blocks * b_r - target_len
        pad_d = num_blocks * b_d - drop_len

        q_blk = F.pad(compressed_states, (0, 0, 0, pad_r)) if pad_r > 0 else compressed_states
        k_blk = F.pad(drop_states, (0, 0, 0, pad_d)) if pad_d > 0 else drop_states
        v_blk = F.pad(drop_proj, (0, 0, 0, pad_d)) if pad_d > 0 else drop_proj
        m_blk = F.pad(drop_valid, (0, pad_d), value=0.0) if pad_d > 0 else drop_valid
        s_blk = F.pad(drop_sal, (0, pad_d), value=1.0) if pad_d > 0 else drop_sal

        q_blk = q_blk.view(bsz * num_blocks, b_r, dim)
        k_blk = k_blk.view(bsz * num_blocks, b_d, dim)
        v_blk = v_blk.view(bsz * num_blocks, b_d, dim)
        m_blk = m_blk.view(bsz * num_blocks, 1, b_d)
        s_blk = s_blk.view(bsz * num_blocks, 1, b_d)

        attn_logits = torch.bmm(q_blk, k_blk.transpose(1, 2)) / math.sqrt(dim)
        attn_logits = attn_logits + torch.log(s_blk.clamp(min=1e-6))

        invalid = m_blk <= 0.0
        has_any_drop = (m_blk.sum(dim=-1, keepdim=True) > 0.0).to(hidden_states.dtype)
        attn_logits = attn_logits.masked_fill(invalid, -1e4)
        attn_probs = F.softmax(attn_logits, dim=-1) * m_blk
        attn_probs = attn_probs / attn_probs.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        absorbed = torch.bmm(attn_probs, v_blk) * has_any_drop
        absorbed = absorbed.view(bsz, num_blocks * b_r, dim)[:, :target_len, :]
        return compressed_states + self.absorption_weight * absorbed

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        compression_ratio: float = 1.0,
        lexical_token_weights: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compress [B, L, D] states by `compression_ratio` in (0, 1]."""
        bsz, seq_len, dim = hidden_states.shape
        if position_ids is None:
            position_ids = (
                torch.arange(seq_len, device=hidden_states.device)
                .unsqueeze(0)
                .expand(bsz, seq_len)
            )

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
        sel_logits, salience_probs = self.compute_salience(
            hidden_states,
            attention_mask,
            local_ctx=local_ctx,
            lexical_token_weights=lexical_token_weights,
        )

        if self.blend_gamma > 0.0 and local_ctx is not None:
            blended_states = hidden_states + self.blend_gamma * local_ctx
        else:
            blended_states = hidden_states

        topk_res = torch.topk(sel_logits, k=target_len, dim=1, sorted=False)
        sorted_indices, _ = torch.sort(topk_res.indices, dim=1)

        gather_idx = sorted_indices.unsqueeze(-1).expand(-1, -1, dim)
        compressed_states = torch.gather(blended_states, dim=1, index=gather_idx)
        kept_salience = torch.gather(salience_probs, dim=1, index=sorted_indices).unsqueeze(-1)

        compressed_states = compressed_states * (1.0 + self.salience_alpha * (kept_salience - 0.5))

        compressed_mask = torch.gather(attention_mask, dim=1, index=sorted_indices)
        compressed_pos = torch.gather(position_ids, dim=1, index=sorted_indices)

        if self.absorption_weight > 0.0 and target_len < seq_len:
            compressed_states = self._block_local_smra(
                compressed_states=compressed_states,
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                salience_probs=salience_probs,
                sorted_indices=sorted_indices,
            )

        return compressed_states, compressed_mask, compressed_pos
