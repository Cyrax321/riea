"""Information retrieval metrics: NDCG@K, Recall@K, MRR@K."""

from __future__ import annotations

import math
from typing import Mapping, Sequence


def dcg_at_k(relevances: Sequence[float], k: int) -> float:
    return sum(
        (2.0 ** rel - 1.0) / math.log2(idx + 2)
        for idx, rel in enumerate(relevances[:k])
        if rel > 0
    )


def ndcg_at_k(ranked_doc_ids: Sequence[str], qrels: Mapping[str, float], k: int = 10) -> float:
    rels = [float(qrels.get(doc_id, 0.0)) for doc_id in ranked_doc_ids[:k]]
    ideal_rels = sorted((float(v) for v in qrels.values() if v > 0), reverse=True)
    idcg = dcg_at_k(ideal_rels, k)
    if idcg <= 0.0:
        return 0.0
    return dcg_at_k(rels, k) / idcg


def recall_at_k(ranked_doc_ids: Sequence[str], qrels: Mapping[str, float], k: int = 10) -> float:
    relevant = {doc_id for doc_id, rel in qrels.items() if rel > 0}
    if not relevant:
        return 0.0
    hits = len(set(ranked_doc_ids[:k]) & relevant)
    return hits / len(relevant)


def mrr_at_k(ranked_doc_ids: Sequence[str], qrels: Mapping[str, float], k: int = 10) -> float:
    for idx, doc_id in enumerate(ranked_doc_ids[:k]):
        if qrels.get(doc_id, 0.0) > 0:
            return 1.0 / (idx + 1)
    return 0.0


def evaluate_retrieval(
    rankings: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, float]],
    k: int = 10,
) -> dict[str, float]:
    """Compute mean NDCG@K, Recall@K, and MRR@K across queries."""
    ndcgs, recalls, mrrs = [], [], []
    for qid, rels in qrels.items():
        ranked = rankings.get(qid, [])
        ndcgs.append(ndcg_at_k(ranked, rels, k=k))
        recalls.append(recall_at_k(ranked, rels, k=k))
        mrrs.append(mrr_at_k(ranked, rels, k=k))

    n = max(1, len(ndcgs))
    return {
        f"ndcg@{k}": sum(ndcgs) / n,
        f"recall@{k}": sum(recalls) / n,
        f"mrr@{k}": sum(mrrs) / n,
    }
