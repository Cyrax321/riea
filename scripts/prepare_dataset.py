"""Prepare commercial-safe or synthetic training datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ria.data.datasets import generate_synthetic_retrieval_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare RIA training dataset.")
    parser.add_argument("--synthetic", action="store_true", help="Generate synthetic dataset")
    parser.add_argument("--num-samples", type=int, default=256)
    parser.add_argument("--teacher-dim", type=int, default=128)
    parser.add_argument("--output", default="data_cache/synthetic_train.jsonl")
    args = parser.parse_args()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.synthetic:
        records = generate_synthetic_retrieval_dataset(
            num_samples=args.num_samples, teacher_dim=args.teacher_dim
        )
        with out.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        print(f"Wrote {len(records)} synthetic records to {out}")


if __name__ == "__main__":
    main()
