"""Run TopK-PercPos hard-negative mining with cached teacher scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ria.data.hard_negative_mining import filter_topk_perc_pos


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine TopK-PercPos hard negatives.")
    parser.add_argument("--input", required=True, help="Input JSONL with candidates")
    parser.add_argument("--output", required=True, help="Output JSONL with filtered negatives")
    parser.add_argument("--perc-threshold", type=float, default=0.95)
    parser.add_argument("--max-negatives", type=int, default=16)
    args = parser.parse_args()

    out_records = []
    for line in Path(args.input).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        negs, scores = filter_topk_perc_pos(
            positive_score=rec["positive_score"],
            candidate_texts=rec["candidates"],
            candidate_scores=rec["candidate_scores"],
            candidate_langs=rec.get("candidate_langs"),
            query_lang=rec.get("lang"),
            perc_threshold=args.perc_threshold,
            max_negatives=args.max_negatives,
        )
        rec["negatives"] = negs
        rec["negative_scores"] = scores
        out_records.append(rec)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in out_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Mined negatives for {len(out_records)} queries -> {out}")


if __name__ == "__main__":
    main()
