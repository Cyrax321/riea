"""Build commercial-safe 100K pilot dataset (train/val Parquet) with strict NanoBEIR-en leakage removal."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from huggingface_hub import hf_hub_download
import pandas as pd
from transformers import AutoTokenizer

from ria.data.deduplication import ContaminationAndDedupFilter
from ria.data.preprocessing import filter_commercial_records
from scripts.run_nanobeir_sanity import ALL_NANOBEIR_SUBSETS, load_nanobeir_subset

PILOT_SHARDS = [
    ("squad_pairs.jsonl.gz", "cc-by-sa-4.0"),
    ("NQ-train_pairs.jsonl.gz", "cc-by-sa-3.0"),
    ("stackexchange_duplicate_questions_title-body_title-body.jsonl.gz", "cc-by-sa-4.0"),
]


def collect_nanobeir_eval_texts() -> list[str]:
    """Collect all queries and corpus passages from all 13 NanoBEIR-en subsets."""
    eval_texts: list[str] = []
    for sub in ALL_NANOBEIR_SUBSETS:
        queries, corpus, _ = load_nanobeir_subset(sub)
        eval_texts.extend(queries.values())
        eval_texts.extend(corpus.values())
    return eval_texts


def stream_pilot_pairs(limit: int = 100000) -> list[dict]:
    """Load balanced commercial-safe retrieval pairs from permissive shards."""
    records: list[dict] = []
    per_shard = (limit // len(PILOT_SHARDS)) + 1
    for idx, (fname, lic) in enumerate(PILOT_SHARDS):
        remaining = limit - len(records)
        if remaining <= 0:
            break
        target_for_shard = remaining if idx == len(PILOT_SHARDS) - 1 else min(per_shard, remaining)
        shard_count = 0
        local_path = hf_hub_download(
            "sentence-transformers/embedding-training-data",
            filename=fname,
            repo_type="dataset",
        )
        with gzip.open(local_path, "rt", encoding="utf-8") as f:
            for line in f:
                if shard_count >= target_for_shard:
                    break
                row = json.loads(line)
                q, p, neg = "", "", None
                if isinstance(row, list) and len(row) >= 2:
                    q, p = str(row[0]), str(row[1])
                    if len(row) >= 3 and isinstance(row[2], str):
                        neg = row[2]
                elif isinstance(row, dict):
                    if "set" in row and isinstance(row["set"], list) and len(row["set"]) >= 2:
                        q, p = str(row["set"][0]), str(row["set"][1])
                    else:
                        q = str(row.get("query") or row.get("anchor") or "")
                        pos_val = row.get("pos") or row.get("positive") or row.get("passage") or ""
                        p = str(pos_val[0] if isinstance(pos_val, list) and pos_val else pos_val)
                        neg_val = row.get("neg") or row.get("negative")
                        neg = str(neg_val[0]) if isinstance(neg_val, list) and neg_val else (str(neg_val) if neg_val else None)
                if not q.strip() or not p.strip():
                    continue
                records.append({
                    "query": q,
                    "positive": p,
                    "negatives": [neg] if neg else [],
                    "license": lic,
                    "source": f"sentence-transformers/embedding-training-data/{fname}",
                })
                shard_count += 1
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare 100K pilot Parquet dataset.")
    parser.add_argument("--limit", type=int, default=100000)
    parser.add_argument("--output-dir", default="artifacts/pilot_100k")
    args = parser.parse_args()

    print("Loading all 13 NanoBEIR-en subsets for zero-leakage hash filter...")
    eval_texts = collect_nanobeir_eval_texts()

    # Over-fetch slightly by 10% to account for dedup/leakage drops
    raw_records = stream_pilot_pairs(limit=int(args.limit * 1.1))
    licensed = filter_commercial_records(raw_records, strict=True)

    dedup = ContaminationAndDedupFilter(eval_texts=eval_texts)
    clean_records = dedup.filter_records(licensed, check_near=False)[: args.limit]

    # Verify zero overlap post-filter
    overlap = sum(
        1 for r in clean_records if dedup.is_contaminated(r["query"]) or dedup.is_contaminated(r["positive"])
    )
    assert overlap == 0, f"Leakage detected: {overlap}"

    # Shuffle across SQuAD, NQ, and StackExchange before 98/2 train/val split
    random.Random(42).shuffle(clean_records)

    split_idx = max(1, int(0.98 * len(clean_records)))
    train_df = pd.DataFrame(clean_records[:split_idx])
    val_df = pd.DataFrame(clean_records[split_idx:])

    tok = AutoTokenizer.from_pretrained("jhu-clsp/mmBERT-small")
    doc_texts = [r["positive"] for r in clean_records]
    doc_lens: list[int] = []
    for i in range(0, len(doc_texts), 1024):
        enc = tok(doc_texts[i : i + 1024], truncation=False, padding=False)
        doc_lens.extend(len(ids) for ids in enc["input_ids"])
    doc_lens_sorted = sorted(doc_lens)
    median_doc_tokens = doc_lens_sorted[len(doc_lens_sorted) // 2] if doc_lens_sorted else 0
    pct_gt_128 = (
        100.0 * sum(1 for x in doc_lens if x > 128) / len(doc_lens) if doc_lens else 0.0
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train_pairs.parquet"
    val_path = out_dir / "val_pairs.parquet"
    train_df.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)

    summary = {
        "source": "sentence-transformers/embedding-training-data",
        "shards": [s[0] for s in PILOT_SHARDS],
        "raw_fetched": len(raw_records),
        "after_license_filter": len(licensed),
        "after_dedup_and_leakage": len(clean_records),
        "dedup_or_leakage_removed": len(licensed) - len(clean_records),
        "nanobeir_overlap": overlap,
        "median_doc_tokens": median_doc_tokens,
        "pct_docs_gt_128_tokens": round(pct_gt_128, 2),
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "train_path": str(train_path),
        "val_path": str(val_path),
    }
    (out_dir / "pilot_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
