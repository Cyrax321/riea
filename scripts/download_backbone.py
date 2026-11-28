"""Download and cache the verified mmBERT backbone and tokenizer locally."""

from __future__ import annotations

import argparse
from pathlib import Path

from transformers import AutoModel, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Download mmBERT backbone.")
    parser.add_argument("--model", default="jhu-clsp/mmBERT-base")
    parser.add_argument("--output-dir", default="artifacts/backbone")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model)
    tok.save_pretrained(out)
    model.save_pretrained(out)
    print(f"Saved {args.model} to {out}")


if __name__ == "__main__":
    main()
