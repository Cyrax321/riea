"""Complete Retrieval Intelligence Agent (RIA) model combining encoder, pooling, MRL, and QAT."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from ria.models.configuration import RIAConfig
from ria.models.encoder import RIAEncoder
from ria.models.pooling import SequencePooling
from ria.models.projection import EmbeddingProjection
from ria.modules.dual_geometry import DualGeometryProjector
from ria.modules.lexical import LexicalHead
from ria.modules.matryoshka import MatryoshkaHead
from ria.modules.quantization import QuantizationHead


class RIAModel(nn.Module):
    """Unified RIA bi-encoder retrieval model."""

    def __init__(self, config: RIAConfig, init_from_pretrained: bool = False) -> None:
        super().__init__()
        self.config = config
        self.encoder = RIAEncoder(config, init_from_pretrained=init_from_pretrained)
        self.pooling = SequencePooling(mode=config.pooling_mode, hidden_size=config.hidden_size)
        self.projection = EmbeddingProjection(
            in_dim=config.hidden_size,
            out_dim=config.projection_dim or config.hidden_size,
            normalize=config.normalize_embeddings,
        )
        self.matryoshka = MatryoshkaHead(
            dims=config.matryoshka_dims,
            weights=config.matryoshka_weights,
        )
        self.quantizer = QuantizationHead()
        self.teacher_projector: DualGeometryProjector | None = (
            DualGeometryProjector(
                student_dim=config.projection_dim or config.hidden_size,
                teacher_dim=config.teacher_dim,
            )
            if config.use_teacher_projection
            else None
        )

    def encode_raw(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        compression_ratio: float | None = None,
    ) -> torch.Tensor:
        """Encode token IDs into full-dimensional normalized embeddings."""
        hidden_states, eff_mask = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            compression_ratio=compression_ratio,
        )
        pooled = self.pooling(hidden_states, eff_mask)
        return self.projection(pooled)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        compression_ratio: float | None = None,
        output_dim: int | None = None,
        precision: str = "fp32",
        return_teacher_proj: bool = False,
        return_lexical: bool = False,
    ) -> dict[str, Any]:
        """Forward pass returning embeddings, optional MRL slices, lexical weights, and teacher proj."""
        if return_lexical:
            hidden_states, eff_mask, lex_weights, lex_l1 = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                compression_ratio=compression_ratio,
                return_lexical=True,
            )
            pooled = self.pooling(hidden_states, eff_mask)
            base_emb = self.projection(pooled)
        else:
            base_emb = self.encode_raw(
                input_ids=input_ids,
                attention_mask=attention_mask,
                compression_ratio=compression_ratio,
            )
            lex_weights, lex_l1 = None, None

        if output_dim is not None:
            emb = self.matryoshka.slice_and_normalize(base_emb, output_dim)
        else:
            emb = base_emb

        emb = self.quantizer(emb, precision=precision)

        outputs: dict[str, Any] = {
            "embeddings": emb,
            "base_embeddings": base_emb,
        }
        if return_teacher_proj and self.teacher_projector is not None:
            outputs["teacher_projected"] = self.teacher_projector(base_emb)
        if return_lexical and lex_weights is not None:
            outputs["lexical_token_weights"] = lex_weights
            outputs["lexical_l1_loss"] = lex_l1
            outputs["lexical_weights"] = LexicalHead.aggregate_sparse_dicts(
                input_ids, lex_weights
            )
        return outputs

    def save_pretrained(self, save_directory: str | Path) -> Path:
        """Save RIAConfig and safetensors weights."""
        path = Path(save_directory)
        path.mkdir(parents=True, exist_ok=True)
        self.config.save_pretrained(path)
        save_file(self.state_dict(), str(path / "model.safetensors"))
        return path

    @classmethod
    def from_pretrained(
        cls,
        load_directory: str | Path,
        init_backbone: bool = False,
        map_location: str = "cpu",
    ) -> "RIAModel":
        """Load RIAModel from a directory containing ria_config.json and model.safetensors."""
        path = Path(load_directory)
        config = RIAConfig.from_pretrained(path)
        model = cls(config, init_from_pretrained=init_backbone)
        weights_path = path / "model.safetensors"
        if weights_path.exists():
            state_dict = load_file(str(weights_path), device=map_location)
            model.load_state_dict(state_dict, strict=False)
        return model
