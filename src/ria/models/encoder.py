"""Multilingual bidirectional encoder wrapping ModernBERT / mmBERT."""

from __future__ import annotations

import logging
from typing import Tuple

import torch
import torch.nn as nn
from transformers import AutoModel, ModernBertConfig, ModernBertModel

from ria.models.configuration import RIAConfig
from ria.modules.adaptive_compression import MidLayerAdaptiveTokenCompression
from ria.modules.lexical import LexicalHead

logger = logging.getLogger(__name__)


class RIAEncoder(nn.Module):
    """Bidirectional ModernBERT encoder with optional Mid-Layer Adaptive Token Compression."""

    def __init__(self, config: RIAConfig, init_from_pretrained: bool = False) -> None:
        super().__init__()
        self.config = config

        if init_from_pretrained and config.backbone_name_or_path:
            logger.info("Loading pretrained backbone: %s", config.backbone_name_or_path)
            self.backbone: ModernBertModel = AutoModel.from_pretrained(
                config.backbone_name_or_path
            )
            # Sync config dimensions from loaded backbone
            bb_cfg = self.backbone.config
            config.hidden_size = bb_cfg.hidden_size
            config.num_hidden_layers = bb_cfg.num_hidden_layers
            config.num_attention_heads = bb_cfg.num_attention_heads
            config.intermediate_size = bb_cfg.intermediate_size
            config.vocab_size = bb_cfg.vocab_size
            config.max_position_embeddings = bb_cfg.max_position_embeddings
        else:
            mb_config = ModernBertConfig(
                vocab_size=config.vocab_size,
                hidden_size=config.hidden_size,
                num_hidden_layers=config.num_hidden_layers,
                num_attention_heads=config.num_attention_heads,
                intermediate_size=config.intermediate_size,
                max_position_embeddings=config.max_position_embeddings,
                local_attention=config.local_attention,
                global_attn_every_n_layers=config.global_attn_every_n_layers,
                global_rope_theta=config.global_rope_theta,
                local_rope_theta=config.local_rope_theta,
                pad_token_id=0,
                bos_token_id=1,
                eos_token_id=2,
                mlp_bias=False,
                attention_bias=False,
                _attn_implementation="sdpa",
            )
            self.backbone = ModernBertModel(mb_config)

        if config.use_ml_atc:
            self.ml_atc: MidLayerAdaptiveTokenCompression | None = (
                MidLayerAdaptiveTokenCompression(
                    hidden_size=config.hidden_size,
                    salience_hidden_dim=config.salience_hidden_dim,
                    min_length_threshold=config.min_length_threshold,
                    preserve_first_k=config.preserve_first_k,
                    blend_gamma=config.compression_blend_gamma,
                )
            )
        else:
            self.ml_atc = None

        if config.use_lexical_head:
            pad_id = getattr(self.backbone.config, "pad_token_id", 0) or 0
            bos_id = getattr(self.backbone.config, "bos_token_id", 1) or 1
            eos_id = getattr(self.backbone.config, "eos_token_id", 2) or 2
            self.lexical_head: LexicalHead | None = LexicalHead(
                hidden_size=config.hidden_size,
                special_token_ids=(pad_id, bos_id, eos_id),
            )
        else:
            self.lexical_head = None

    def enable_gradient_checkpointing(self) -> None:
        """Enable gradient checkpointing on the ModernBERT backbone for 16GB GPUs."""
        if hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable()

    def _prepare_masks_and_rope(
        self,
        attention_mask: torch.Tensor,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> Tuple[dict[str, torch.Tensor | None], dict[str, Tuple[torch.Tensor, torch.Tensor]]]:
        """Build attention_mask_mapping and RoPE position_embeddings for ModernBertModel."""
        from transformers.models.modernbert.modeling_modernbert import (
            create_bidirectional_mask,
            create_bidirectional_sliding_window_mask,
        )

        mask_kwargs = {
            "config": self.backbone.config,
            "inputs_embeds": hidden_states,
            "attention_mask": attention_mask,
        }
        attention_mask_mapping = {
            "full_attention": create_bidirectional_mask(**mask_kwargs),
            "sliding_attention": create_bidirectional_sliding_window_mask(**mask_kwargs),
        }
        position_embeddings = {}
        for layer_type in set(self.backbone.config.layer_types):
            position_embeddings[layer_type] = self.backbone.rotary_emb(
                hidden_states, position_ids, layer_type
            )
        return attention_mask_mapping, position_embeddings

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        compression_ratio: float | None = None,
        return_lexical: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor] | Tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Run early layers -> optional LexicalHead & ML-ATC -> late layers."""
        bsz, seq_len = input_ids.shape
        if attention_mask is None:
            attention_mask = torch.ones((bsz, seq_len), dtype=torch.long, device=input_ids.device)

        ratio = (
            self.config.default_compression_ratio
            if compression_ratio is None
            else compression_ratio
        )

        hidden_states = self.backbone.embeddings(input_ids=input_ids)
        position_ids = (
            torch.arange(seq_len, device=input_ids.device)
            .unsqueeze(0)
            .expand(bsz, seq_len)
        )

        split_idx = self.config.compression_layer
        layers = self.backbone.layers

        mask_mapping, pos_emb_mapping = self._prepare_masks_and_rope(
            attention_mask, hidden_states, position_ids
        )

        # Early layers (0 .. split_idx - 1)
        for layer in layers[:split_idx]:
            layer_out = layer(
                hidden_states,
                attention_mask=mask_mapping[layer.attention_type],
                position_embeddings=pos_emb_mapping[layer.attention_type],
            )
            hidden_states = layer_out[0] if isinstance(layer_out, tuple) else layer_out

        # Pre-compression Layer-6 Hybrid Lexical (Sparse) Head
        lex_weights: torch.Tensor | None = None
        lex_l1: torch.Tensor | None = None
        if self.lexical_head is not None:
            lex_weights, lex_l1 = self.lexical_head(hidden_states, input_ids, attention_mask)

        # Mid-Layer Adaptive Token Compression (ML-ATC)
        if self.ml_atc is not None and ratio < 1.0:
            prev_len = hidden_states.size(1)
            hidden_states, attention_mask, position_ids = self.ml_atc(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                compression_ratio=ratio,
                lexical_token_weights=lex_weights,
            )
            if hidden_states.size(1) != prev_len:
                mask_mapping, pos_emb_mapping = self._prepare_masks_and_rope(
                    attention_mask, hidden_states, position_ids
                )

        # Late layers (split_idx .. N - 1)
        for layer in layers[split_idx:]:
            layer_out = layer(
                hidden_states,
                attention_mask=mask_mapping[layer.attention_type],
                position_embeddings=pos_emb_mapping[layer.attention_type],
            )
            hidden_states = layer_out[0] if isinstance(layer_out, tuple) else layer_out

        hidden_states = self.backbone.final_norm(hidden_states)
        if return_lexical:
            return hidden_states, attention_mask, lex_weights, lex_l1
        return hidden_states, attention_mask
