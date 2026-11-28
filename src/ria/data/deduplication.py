"""Exact SHA-256 deduplication, 5-gram Jaccard near-dedup, and eval contamination filter."""

from __future__ import annotations

import hashlib
from typing import Iterable

from ria.data.preprocessing import normalize_text


def text_sha256(text: str) -> str:
    norm = normalize_text(text).lower()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def word_ngrams(text: str, n: int = 5) -> set[str]:
    tokens = normalize_text(text).lower().split()
    if len(tokens) < n:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class ContaminationAndDedupFilter:
    """Filters exact duplicates, near-duplicates, and evaluation set overlap."""

    def __init__(
        self,
        eval_texts: Iterable[str] = (),
        jaccard_threshold: float = 0.85,
        ngram_size: int = 5,
    ) -> None:
        self.jaccard_threshold = jaccard_threshold
        self.ngram_size = ngram_size
        self.eval_hashes: set[str] = {text_sha256(t) for t in eval_texts if t}
        self.seen_hashes: set[str] = set()
        self.seen_ngrams: list[set[str]] = []

    def is_contaminated(self, text: str) -> bool:
        return text_sha256(text) in self.eval_hashes

    def is_duplicate(self, text: str, check_near: bool = True) -> bool:
        h = text_sha256(text)
        if h in self.seen_hashes:
            return True
        if check_near:
            grams = word_ngrams(text, self.ngram_size)
            for prev in self.seen_ngrams:
                if jaccard_similarity(grams, prev) >= self.jaccard_threshold:
                    return True
            self.seen_ngrams.append(grams)
        self.seen_hashes.add(h)
        return False

    def filter_records(
        self,
        records: Iterable[dict],
        check_near: bool = True,
    ) -> list[dict]:
        clean: list[dict] = []
        for rec in records:
            q = rec.get("query", "")
            p = rec.get("positive", "")
            if self.is_contaminated(q) or self.is_contaminated(p):
                continue
            if self.is_duplicate(f"{q} || {p}", check_near=check_near):
                continue
            clean.append(rec)
        return clean
