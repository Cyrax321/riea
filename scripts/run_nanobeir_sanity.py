"""NanoBEIR-en baseline & sanity evaluation harness (EXP-001 / validation gate).

Evaluates Hugging Face baselines or local Riea checkpoints on sentence-transformers/NanoBEIR-en
across Dense (FP32, INT8, Binary at 384D/128D), Dense+Lexical hybrid, and rho=0.5 compression.
"""

from __future__ import annotations

import argparse
import json
import time

from datasets import load_dataset
import torch
import torch.nn.functional as F

from ria.data.collator import HashTokenizer
from ria.evaluation.benchmarking import measure_rss_mb
from ria.evaluation.metrics import evaluate_retrieval
from ria.inference.embedder import RIAEmbedder
from ria.models.configuration import RIAConfig
from ria.models.ria_model import RIAModel


ALL_NANOBEIR_SUBSETS = [
    "climatefever",
    "dbpedia",
    "fever",
    "fiqa",
    "hotpotqa",
    "msmarco",
    "nfcorpus",
    "nq",
    "quoraretrieval",
    "scidocs",
    "arguana",
    "scifact",
    "touche2020",
]


def load_nanobeir_subset(subset: str, max_docs: int | None = None):
    queries_ds = load_dataset("sentence-transformers/NanoBEIR-en", f"{subset}-queries", split="train")
    corpus_ds = load_dataset("sentence-transformers/NanoBEIR-en", f"{subset}-corpus", split="train")
    qrels_ds = load_dataset("sentence-transformers/NanoBEIR-en", f"{subset}-qrels", split="train")

    queries = {str(r["_id"]): str(r["text"]) for r in queries_ds}
    corpus = {str(r["_id"]): str(r["text"]) for r in corpus_ds}
    if max_docs is not None and len(corpus) > max_docs:
        kept_keys = list(corpus.keys())[:max_docs]
        corpus = {k: corpus[k] for k in kept_keys}

    qrels: dict[str, dict[str, float]] = {}
    for r in qrels_ds:
        qid = str(r["query-id"])
        cid = str(r["corpus-id"])
        if qid in queries and cid in corpus:
            qrels.setdefault(qid, {})[cid] = float(r.get("score", 1.0))

    queries = {qid: queries[qid] for qid in qrels}
    return queries, corpus, qrels


def _lexical_score_matrix(
    q_dicts: list[dict[int, float]],
    c_dicts: list[dict[int, float]],
) -> torch.Tensor:
    scores = torch.zeros((len(q_dicts), len(c_dicts)), dtype=torch.float32)
    for i, qm in enumerate(q_dicts):
        if not qm:
            continue
        for j, cm in enumerate(c_dicts):
            s = 0.0
            for tid, qw in qm.items():
                if tid in cm:
                    s += qw * cm[tid]
            scores[i, j] = s
    # Normalize per query row for stable blending with cosine similarity
    row_max = scores.amax(dim=1, keepdim=True).clamp(min=1e-6)
    return scores / row_max


def evaluate_subset_modes(
    embedder: RIAEmbedder,
    queries: dict[str, str],
    corpus: dict[str, str],
    qrels: dict[str, dict[str, float]],
    dims: list[int],
    hybrid_alpha: float = 0.85,
) -> dict[str, dict[str, float]]:
    q_ids = list(queries.keys())
    c_ids = list(corpus.keys())
    q_texts = [queries[k] for k in q_ids]
    c_texts = [corpus[k] for k in c_ids]

    results: dict[str, dict[str, float]] = {}
    latencies_ms: list[float] = []

    for dim in dims:
        for prec in ["fp32", "int8", "binary"]:
            q_vecs = embedder.encode_query(q_texts, output_dim=dim, precision=prec)
            t0 = time.perf_counter()
            c_vecs = embedder.encode_documents(
                c_texts, output_dim=dim, compression_ratio=1.0, precision=prec
            )
            dt = (time.perf_counter() - t0) * 1000.0 / max(1, len(c_texts))
            latencies_ms.append(dt)

            scores = embedder.similarity(q_vecs, c_vecs)
            top = torch.topk(scores, k=min(10, len(c_ids)), dim=1).indices.tolist()
            rankings = {qid: [c_ids[i] for i in row] for qid, row in zip(q_ids, top)}
            results[f"dense_{prec}_{dim}d_rho1.0"] = evaluate_retrieval(rankings, qrels, k=10)

        # Compressed document encoding (rho=0.5)
        q_vecs = embedder.encode_query(q_texts, output_dim=dim, precision="fp32")
        c_comp = embedder.encode_documents(
            c_texts, output_dim=dim, compression_ratio=0.5, precision="fp32"
        )
        scores_comp = embedder.similarity(q_vecs, c_comp)
        top_comp = torch.topk(scores_comp, k=min(10, len(c_ids)), dim=1).indices.tolist()
        rankings_comp = {qid: [c_ids[i] for i in row] for qid, row in zip(q_ids, top_comp)}
        results[f"dense_fp32_{dim}d_rho0.5"] = evaluate_retrieval(rankings_comp, qrels, k=10)

    # Dense + Lexical hybrid (if LexicalHead is enabled)
    if getattr(embedder.model.encoder, "lexical_head", None) is not None:
        with torch.no_grad():
            q_tok = embedder.tokenizer(
                q_texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
            )
            c_tok = embedder.tokenizer(
                c_texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
            )
            q_out = embedder.model(
                q_tok["input_ids"].to(embedder.device),
                q_tok["attention_mask"].to(embedder.device),
                output_dim=dims[0],
                return_lexical=True,
            )
            c_out = embedder.model(
                c_tok["input_ids"].to(embedder.device),
                c_tok["attention_mask"].to(embedder.device),
                output_dim=dims[0],
                return_lexical=True,
            )
            s_dense = embedder.similarity(q_out["embeddings"].cpu(), c_out["embeddings"].cpu())
            s_lex = _lexical_score_matrix(q_out["lexical_weights"], c_out["lexical_weights"])
            s_hyb = hybrid_alpha * s_dense + (1.0 - hybrid_alpha) * s_lex
            top_h = torch.topk(s_hyb, k=min(10, len(c_ids)), dim=1).indices.tolist()
            rankings_h = {qid: [c_ids[i] for i in row] for qid, row in zip(q_ids, top_h)}
            results[f"hybrid_{dims[0]}d"] = evaluate_retrieval(rankings_h, qrels, k=10)

    results["_efficiency"] = {
        "p50_ms_per_doc": float(sorted(latencies_ms)[len(latencies_ms) // 2]),
        "peak_rss_mb": float(measure_rss_mb()),
    }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="NanoBEIR-en sanity & baseline harness.")
    parser.add_argument("--checkpoint", default=None, help="Local Riea checkpoint or HF model ID")
    parser.add_argument("--subsets", nargs="+", default=["scifact"], help="NanoBEIR subsets")
    parser.add_argument("--dims", nargs="+", type=int, default=[384, 128])
    parser.add_argument("--smoke-synthetic", action="store_true", help="Offline smoke test without HF download")
    parser.add_argument("--max-docs", type=int, default=None)
    args = parser.parse_args()

    if args.smoke_synthetic:
        cfg = RIAConfig.mini_test()
        model = RIAModel(cfg, init_from_pretrained=False)
        tok = HashTokenizer(vocab_size=cfg.vocab_size, max_length=128)
        embedder = RIAEmbedder(model, tok, device="cpu")
        queries = {"q1": "semantic retrieval", "q2": "matryoshka quantization"}
        corpus = {
            "d1": "semantic retrieval dense vector",
            "d2": "matryoshka quantization int8",
            "d3": "unrelated ocean biology",
        }
        qrels = {"q1": {"d1": 1.0}, "q2": {"d2": 1.0}}
        res = evaluate_subset_modes(embedder, queries, corpus, qrels, dims=[64, 32])
        print(json.dumps({"smoke_synthetic": res}, indent=2))
        return

    embedder = RIAEmbedder.from_pretrained(args.checkpoint or "BAAI/bge-small-en-v1.5")
    all_out = {}
    for sub in args.subsets:
        q, c, qr = load_nanobeir_subset(sub, max_docs=args.max_docs)
        all_out[sub] = evaluate_subset_modes(embedder, q, c, qr, dims=args.dims)
    print(json.dumps(all_out, indent=2))


if __name__ == "__main__":
    main()
