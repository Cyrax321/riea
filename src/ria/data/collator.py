"""Batch collator for RIA training stages."""

from __future__ import annotations

from typing import Any, Callable

import torch


class HashTokenizer:
    """Deterministic fallback character/whitespace hash tokenizer for offline unit tests."""

    def __init__(self, vocab_size: int = 1024, max_length: int = 128) -> None:
        self.vocab_size = vocab_size
        self.model_max_length = max_length
        self.pad_token_id = 0
        self.cls_token_id = 1

    def __call__(
        self,
        texts: list[str],
        padding: bool = True,
        truncation: bool = True,
        max_length: int | None = None,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        max_len = max_length or self.model_max_length
        encoded: list[list[int]] = []
        for text in texts:
            words = text.lower().split()
            ids = [self.cls_token_id] + [
                2 + (abs(hash(w)) % (self.vocab_size - 2)) for w in words
            ]
            if truncation:
                ids = ids[:max_len]
            encoded.append(ids)

        batch_max = max(len(x) for x in encoded) if padding else len(encoded[0])
        input_ids = torch.zeros((len(encoded), batch_max), dtype=torch.long)
        attention_mask = torch.zeros((len(encoded), batch_max), dtype=torch.long)
        for i, ids in enumerate(encoded):
            input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            attention_mask[i, : len(ids)] = 1

        return {"input_ids": input_ids, "attention_mask": attention_mask}


class RetrievalCollator:
    """Tokenizes queries, positives, optional hard negatives, and teacher targets."""

    def __init__(
        self,
        tokenizer: Callable[..., dict[str, torch.Tensor]],
        max_length: int = 512,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        queries = [item["query"] for item in batch]
        positives = [item["positive"] for item in batch]

        q_tok = self.tokenizer(
            queries, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
        )
        p_tok = self.tokenizer(
            positives, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
        )

        out: dict[str, Any] = {
            "query_input_ids": q_tok["input_ids"],
            "query_attention_mask": q_tok["attention_mask"],
            "pos_input_ids": p_tok["input_ids"],
            "pos_attention_mask": p_tok["attention_mask"],
        }

        if all("negatives" in item and len(item["negatives"]) > 0 for item in batch):
            num_negs = min(len(item["negatives"]) for item in batch)
            flat_negs = [n for item in batch for n in item["negatives"][:num_negs]]
            n_tok = self.tokenizer(
                flat_negs, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
            )
            out["neg_input_ids"] = n_tok["input_ids"]
            out["neg_attention_mask"] = n_tok["attention_mask"]
            out["num_negatives"] = num_negs

        if all("teacher_query_emb" in item for item in batch):
            out["teacher_query_emb"] = torch.tensor(
                [item["teacher_query_emb"] for item in batch], dtype=torch.float32
            )
        if all("teacher_pos_emb" in item for item in batch):
            out["teacher_pos_emb"] = torch.tensor(
                [item["teacher_pos_emb"] for item in batch], dtype=torch.float32
            )
        if all("teacher_scores" in item for item in batch):
            n_scores = 1 + out.get("num_negatives", 0)
            out["teacher_scores"] = torch.tensor(
                [item["teacher_scores"][:n_scores] for item in batch], dtype=torch.float32
            )

        return out
