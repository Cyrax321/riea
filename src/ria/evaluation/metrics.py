"""Information retrieval metrics: NDCG@K, Recall@K, MRR@K, MAP@K, Precision@K."""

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


def precision_at_k(ranked_doc_ids: Sequence[str], qrels: Mapping[str, float], k: int = 10) -> float:
    top_k = ranked_doc_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for doc_id in top_k if qrels.get(doc_id, 0.0) > 0)
    return hits / len(top_k)


def average_precision_at_k(ranked_doc_ids: Sequence[str], qrels: Mapping[str, float], k: int = 10) -> float:
    relevant = {doc_id for doc_id, rel in qrels.items() if rel > 0}
    if not relevant:
        return 0.0
    hits = 0
    sum_prec = 0.0
    for idx, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        if doc_id in relevant:
            hits += 1
            sum_prec += hits / idx
    return sum_prec / min(len(relevant), k)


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


def evaluate_retrieval_suite(
    rankings: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, float]],
) -> dict[str, float]:
    """Compute Recall@{1,5,10}, NDCG@10, MRR@10, MAP@10, and Precision@10."""
    metrics = {
        "recall@1": [],
        "recall@5": [],
        "recall@10": [],
        "ndcg@10": [],
        "mrr@10": [],
        "map@10": [],
        "precision@10": [],
    }
    for qid, rels in qrels.items():
        ranked = rankings.get(qid, [])
        metrics["recall@1"].append(recall_at_k(ranked, rels, k=1))
        metrics["recall@5"].append(recall_at_k(ranked, rels, k=5))
        metrics["recall@10"].append(recall_at_k(ranked, rels, k=10))
        metrics["ndcg@10"].append(ndcg_at_k(ranked, rels, k=10))
        metrics["mrr@10"].append(mrr_at_k(ranked, rels, k=10))
        metrics["map@10"].append(average_precision_at_k(ranked, rels, k=10))
        metrics["precision@10"].append(precision_at_k(ranked, rels, k=10))

    n = max(1, len(qrels))
    return {name: sum(vals) / n for name, vals in metrics.items()}
