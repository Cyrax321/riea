"""Evaluate a RIA checkpoint on retrieval metrics."""

from __future__ import annotations

import argparse
import json

from ria.evaluation.beir import evaluate_biencoder_retrieval
from ria.inference.embedder import RIAEmbedder


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RIA model.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dim", type=int, default=None)
    parser.add_argument("--compression-ratio", type=float, default=1.0)
    parser.add_argument("--precision", default="fp32", choices=["fp32", "int8", "binary"])
    parser.add_argument("--hash-tokenizer", action="store_true")
    args = parser.parse_args()

    embedder = RIAEmbedder.from_pretrained(
        args.checkpoint, use_fast_hash_tokenizer=args.hash_tokenizer
    )
    queries = {
        "q1": "How does mid-layer adaptive token compression work?",
        "q2": "What is Matryoshka representation learning?",
    }
    corpus = {
        "d1": "Mid-layer adaptive token compression reduces sequence length after layer 6.",
        "d2": "Matryoshka representation learning trains nested 768 to 128 dimensions.",
        "d3": "Sourdough fermentation relies on wild yeast and lactic acid bacteria.",
    }
    qrels = {"q1": {"d1": 1.0}, "q2": {"d2": 1.0}}
    metrics = evaluate_biencoder_retrieval(
        embedder,
        queries,
        corpus,
        qrels,
        k=3,
        output_dim=args.dim,
        compression_ratio=args.compression_ratio,
        precision=args.precision,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
