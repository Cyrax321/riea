"""BEIR / NanoBEIR style retrieval evaluation runner."""

from __future__ import annotations

from typing import Mapping

import torch

from ria.evaluation.metrics import evaluate_retrieval
from ria.inference.embedder import RIAEmbedder


def evaluate_biencoder_retrieval(
    embedder: RIAEmbedder,
    queries: Mapping[str, str],
    corpus: Mapping[str, str],
    qrels: Mapping[str, Mapping[str, float]],
    k: int = 10,
    output_dim: int | None = None,
    compression_ratio: float = 1.0,
    precision: str = "fp32",
    batch_size: int = 32,
) -> dict[str, float]:
    """Encode queries & corpus and compute NDCG@K, Recall@K, MRR@K."""
    q_ids = list(queries.keys())
    c_ids = list(corpus.keys())
    q_texts = [queries[qid] for qid in q_ids]
    c_texts = [corpus[cid] for cid in c_ids]

    q_vecs = embedder.encode_query(
        q_texts, batch_size=batch_size, output_dim=output_dim, precision=precision
    )
    c_vecs = embedder.encode_documents(
        c_texts,
        batch_size=batch_size,
        output_dim=output_dim,
        compression_ratio=compression_ratio,
        precision=precision,
    )

    scores = embedder.similarity(q_vecs, c_vecs)  # [N_q, N_c]
    topk = min(k, len(c_ids))
    top_indices = torch.topk(scores, k=topk, dim=1).indices.tolist()

    rankings = {
        qid: [c_ids[idx] for idx in row]
        for qid, row in zip(q_ids, top_indices)
    }
    return evaluate_retrieval(rankings, qrels, k=k)
