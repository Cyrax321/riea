"""Separate teacher inference infrastructure for distillation and hard-negative mining."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


class TeacherEncoder:
    """Loads an open-weight teacher (e.g. Qwen3-Embedding-4B) for offline scoring."""

    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen3-Embedding-4B",
        device: str | None = None,
        max_length: int = 2048,
    ) -> None:
        self.model_name = model_name_or_path
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModel.from_pretrained(model_name_or_path).to(self.device).eval()

    @torch.no_grad()
    def encode(self, texts: Sequence[str], batch_size: int = 16) -> np.ndarray:
        """Encode texts in batches into L2-normalized float32 embeddings."""
        all_embs: list[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            chunk = list(texts[i : i + batch_size])
            inputs = self.tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            outputs = self.model(**inputs)
            mask = inputs["attention_mask"].unsqueeze(-1).float()
            pooled = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            normed = F.normalize(pooled, p=2, dim=-1)
            all_embs.append(normed.cpu().numpy().astype(np.float32))
        return np.concatenate(all_embs, axis=0) if all_embs else np.zeros((0, 0), dtype=np.float32)

    @staticmethod
    def score_pairs(query_embs: np.ndarray, doc_embs: np.ndarray) -> np.ndarray:
        """Compute cosine similarity matrix [N_q, N_d] from normalized embeddings."""
        return np.matmul(query_embs, doc_embs.T)
