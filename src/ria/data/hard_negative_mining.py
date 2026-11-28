"""Positive-Aware Cross-Lingual Hard-Negative Mining (TopK-PercPos) & Teacher Cache."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np


def filter_topk_perc_pos(
    positive_score: float,
    candidate_texts: Sequence[str],
    candidate_scores: Sequence[float],
    candidate_langs: Sequence[str] | None = None,
    query_lang: str | None = None,
    perc_threshold: float = 0.95,
    max_negatives: int = 16,
    cross_lingual_ratio: float = 0.25,
) -> tuple[list[str], list[float]]:
    """Apply NV-Retriever TopK-PercPos filtering and cross-lingual negative balancing.

    Discards any candidate negative with score > perc_threshold * positive_score
    when positive_score > 0 (or > positive_score - (1 - perc_threshold) * |positive_score|).
    """
    if positive_score >= 0:
        cutoff = perc_threshold * positive_score
    else:
        cutoff = positive_score - (1.0 - perc_threshold) * abs(positive_score)

    same_lang: list[tuple[str, float]] = []
    cross_lang: list[tuple[str, float]] = []

    langs = candidate_langs if candidate_langs is not None else [None] * len(candidate_texts)
    for text, score, lang in zip(candidate_texts, candidate_scores, langs):
        if score > cutoff:
            continue
        if query_lang and lang and lang != query_lang:
            cross_lang.append((text, float(score)))
        else:
            same_lang.append((text, float(score)))

    # Sort descending by hardness (highest surviving score first)
    same_lang.sort(key=lambda x: x[1], reverse=True)
    cross_lang.sort(key=lambda x: x[1], reverse=True)

    n_cross = min(len(cross_lang), int(round(max_negatives * cross_lingual_ratio)))
    n_same = max_negatives - n_cross

    selected = same_lang[:n_same] + cross_lang[:n_cross]
    if len(selected) < max_negatives:
        # Backfill from whichever pool still has candidates
        remaining = same_lang[n_same:] + cross_lang[n_cross:]
        remaining.sort(key=lambda x: x[1], reverse=True)
        selected.extend(remaining[: max_negatives - len(selected)])

    return [t for t, _ in selected], [s for _, s in selected]


class TeacherScoreCache:
    """Disk-backed JSONL/Parquet cache for precomputed teacher scores and embeddings."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def save_scores(self, name: str, records: list[dict]) -> Path:
        out_path = self.cache_dir / f"{name}_scores.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return out_path

    def load_scores(self, name: str) -> list[dict]:
        in_path = self.cache_dir / f"{name}_scores.jsonl"
        with in_path.open("r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def save_embeddings(self, name: str, embeddings: np.ndarray) -> Path:
        out_path = self.cache_dir / f"{name}_emb.npy"
        np.save(out_path, embeddings.astype(np.float32))
        return out_path

    def load_embeddings(self, name: str) -> np.ndarray:
        return np.load(self.cache_dir / f"{name}_emb.npy")
