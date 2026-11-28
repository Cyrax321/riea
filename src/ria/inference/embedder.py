"""High-level user-facing retrieval API: RIAEmbedder."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
from transformers import AutoTokenizer

from ria.data.collator import HashTokenizer
from ria.inference.similarity import cosine_similarity
from ria.models.configuration import RIAConfig
from ria.models.ria_model import RIAModel


class RIAEmbedder:
    """Clean inference interface for RIA-Base-307M and RIA-Tiny-140M."""

    def __init__(
        self,
        model: RIAModel,
        tokenizer,
        device: str | torch.device = "cpu",
        max_length: int = 8192,
    ) -> None:
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.max_length = min(max_length, model.config.max_position_embeddings)

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str | Path,
        device: str = "cpu",
        init_backbone: bool = False,
        use_fast_hash_tokenizer: bool = False,
    ) -> "RIAEmbedder":
        """Load a trained RIA checkpoint or initialize from a local directory."""
        path = Path(model_name_or_path)
        if path.exists() and (path / "ria_config.json").exists():
            model = RIAModel.from_pretrained(path, init_backbone=init_backbone, map_location=device)
            tok_path = path if (path / "tokenizer_config.json").exists() else model.config.backbone_name_or_path
        else:
            cfg = RIAConfig(backbone_name_or_path=str(model_name_or_path))
            model = RIAModel(cfg, init_from_pretrained=True)
            tok_path = str(model_name_or_path)

        if use_fast_hash_tokenizer or not tok_path:
            tokenizer = HashTokenizer(
                vocab_size=model.config.vocab_size,
                max_length=model.config.max_position_embeddings,
            )
        else:
            tokenizer = AutoTokenizer.from_pretrained(tok_path)

        return cls(model=model, tokenizer=tokenizer, device=device)

    @torch.no_grad()
    def encode(
        self,
        texts: str | Sequence[str],
        batch_size: int = 32,
        output_dim: int | None = None,
        compression_ratio: float = 1.0,
        precision: str = "fp32",
        max_length: int | None = None,
    ) -> torch.Tensor:
        """Encode a single string or sequence of strings into embeddings."""
        single = isinstance(texts, str)
        text_list = [texts] if single else list(texts)
        if not text_list:
            dim = output_dim or self.model.config.projection_dim or self.model.config.hidden_size
            return torch.zeros((0, dim), dtype=torch.float32)

        eff_max_len = min(max_length or self.max_length, self.model.config.max_position_embeddings)
        outputs: list[torch.Tensor] = []

        for i in range(0, len(text_list), batch_size):
            chunk = text_list[i : i + batch_size]
            tok = self.tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=eff_max_len,
                return_tensors="pt",
            )
            input_ids = tok["input_ids"].to(self.device)
            attention_mask = tok["attention_mask"].to(self.device)
            res = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                compression_ratio=compression_ratio,
                output_dim=output_dim,
                precision=precision,
            )
            outputs.append(res["embeddings"].cpu())

        stacked = torch.cat(outputs, dim=0)
        return stacked.squeeze(0) if single else stacked

    def encode_query(
        self,
        query: str | Sequence[str],
        output_dim: int | None = None,
        precision: str = "fp32",
        **kwargs,
    ) -> torch.Tensor:
        """Encode query text(s) without token compression (rho=1.0)."""
        return self.encode(
            query,
            output_dim=output_dim,
            compression_ratio=1.0,
            precision=precision,
            **kwargs,
        )

    def encode_documents(
        self,
        documents: str | Sequence[str],
        output_dim: int | None = None,
        compression_ratio: float | None = None,
        precision: str = "fp32",
        **kwargs,
    ) -> torch.Tensor:
        """Encode document text(s) with optional ML-ATC compression ratio."""
        ratio = (
            self.model.config.default_compression_ratio
            if compression_ratio is None
            else compression_ratio
        )
        return self.encode(
            documents,
            output_dim=output_dim,
            compression_ratio=ratio,
            precision=precision,
            **kwargs,
        )

    @staticmethod
    def similarity(
        query_vectors: torch.Tensor,
        document_vectors: torch.Tensor,
    ) -> torch.Tensor:
        """Compute cosine similarity between query and document vectors."""
        return cosine_similarity(query_vectors, document_vectors)
