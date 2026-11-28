"""Text normalization, license auditing, and record validation utilities."""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable

COMMERCIAL_ALLOWED_LICENSES = {
    "apache-2.0",
    "mit",
    "bsd-3-clause",
    "bsd-2-clause",
    "cc-by-4.0",
    "cc-by-3.0",
    "cc-by-sa-4.0",
    "cc-by-sa-3.0",
    "cc0-1.0",
    "odc-by",
    "opus-open",
}

RESTRICTED_NON_COMMERCIAL_TAGS = {
    "msmarco",
    "ms-marco",
    "mmarco",
    "ms-marco-non-commercial",
    "cc-by-nc",
    "cc-by-nc-4.0",
    "non-commercial",
}


def normalize_text(text: str) -> str:
    """Normalize Unicode (NFKC) and collapse redundant whitespace."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def is_commercial_safe(license_str: str | None, source_name: str = "") -> bool:
    """Return True only if license and source name are free of non-commercial terms."""
    lic = (license_str or "").lower().strip()
    src = source_name.lower().strip()
    for tag in RESTRICTED_NON_COMMERCIAL_TAGS:
        if tag in lic or tag in src:
            return False
    if not lic:
        return False
    return any(allowed in lic for allowed in COMMERCIAL_ALLOWED_LICENSES)


def filter_commercial_records(
    records: Iterable[dict],
    strict: bool = True,
) -> list[dict]:
    """Filter records to strictly exclude non-commercial sources when strict=True."""
    kept: list[dict] = []
    for rec in records:
        if strict and not is_commercial_safe(rec.get("license"), rec.get("source", "")):
            continue
        query = normalize_text(rec.get("query", ""))
        pos = normalize_text(rec.get("positive", ""))
        if not query or not pos:
            continue
        negs = [normalize_text(n) for n in rec.get("negatives", []) if normalize_text(n)]
        out = dict(rec)
        out["query"] = query
        out["positive"] = pos
        out["negatives"] = negs
        kept.append(out)
    return kept
