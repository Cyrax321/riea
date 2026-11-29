"""NanoBEIR-en baseline & sanity evaluation harness (EXP-001 / validation gate).

Evaluates Hugging Face baselines or local Riea checkpoints on sentence-transformers/NanoBEIR-en
across Dense (FP32, INT8, Binary), Dense+Lexical hybrid, and rho=0.5 compression.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from datasets import load_dataset
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer

from ria.data.collator import HashTokenizer
from ria.evaluation.benchmarking import measure_rss_mb
from ria.evaluation.metrics import evaluate_retrieval_suite
from ria.inference.embedder import RIAEmbedder
from ria.models.configuration import RIAConfig
from ria.models.pooling import SequencePooling
from ria.models.ria_model import RIAModel
from ria.modules.quantization import quantize_binary_ste, quantize_int8_ste


ALL_NANOBEIR_SUBSETS = [
    "NanoClimateFEVER",
    "NanoDBPedia",
    "NanoFEVER",
    "NanoFiQA2018",
    "NanoHotpotQA",
    "NanoMSMARCO",
    "NanoNFCorpus",
    "NanoNQ",
    "NanoQuoraRetrieval",
    "NanoSCIDOCS",
    "NanoArguAna",
    "NanoSciFact",
    "NanoTouche2020",
]

OFFICIAL_QUERY_PREFIXES = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "Snowflake/snowflake-arctic-embed-m-v2.0": "query: ",
    "jhu-clsp/mmBERT-small": "",
}

OFFICIAL_POOLING_MODES = {
    "BAAI/bge-small-en-v1.5": "cls",
    "Snowflake/snowflake-arctic-embed-m-v2.0": "cls",
    "jhu-clsp/mmBERT-small": "mean",
}


class HFBaselineEmbedder:
    """Lightweight wrapper for evaluating standard Hugging Face baseline encoders."""

    def __init__(self, model_name_or_path: str, device: str = "cpu") -> None:
        self.model_name = model_name_or_path
        self.device = torch.device(device)
        trust = "arctic" in model_name_or_path.lower()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=trust)
        self.model = AutoModel.from_pretrained(model_name_or_path, trust_remote_code=trust).to(self.device).eval()
        pool_mode = OFFICIAL_POOLING_MODES.get(model_name_or_path, "mean")
        self.pooling = SequencePooling(mode=pool_mode)

    @torch.no_grad()
    def _encode(
        self,
        texts: list[str],
        batch_size: int = 32,
        output_dim: int | None = None,
        precision: str = "fp32",
        max_length: int = 512,
    ) -> torch.Tensor:
        out_vecs: list[torch.Tensor] = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            tok = self.tokenizer(
                chunk, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            ).to(self.device)
            res = self.model(**tok)
            pooled = self.pooling(res.last_hidden_state, tok["attention_mask"])
            if output_dim is not None and output_dim < pooled.size(-1):
                pooled = pooled[..., :output_dim]
            normed = F.normalize(pooled.float(), p=2, dim=-1)
            if precision == "int8":
                normed = quantize_int8_ste(normed)
            elif precision == "binary":
                normed = quantize_binary_ste(normed)
            out_vecs.append(normed.cpu())
        return torch.cat(out_vecs, dim=0)

    def encode_query(self, texts: list[str], output_dim: int | None = None, precision: str = "fp32", **_) -> torch.Tensor:
        return self._encode(texts, output_dim=output_dim, precision=precision)

    def encode_documents(self, texts: list[str], output_dim: int | None = None, precision: str = "fp32", **_) -> torch.Tensor:
        return self._encode(texts, output_dim=output_dim, precision=precision)

    @staticmethod
    def similarity(q_vecs: torch.Tensor, d_vecs: torch.Tensor) -> torch.Tensor:
        return torch.matmul(F.normalize(q_vecs, p=2, dim=-1), F.normalize(d_vecs, p=2, dim=-1).T)


_NANOBEIR_CACHE: dict[str, object] = {}


def load_nanobeir_subset(subset: str, max_docs: int | None = None):
    if "queries" not in _NANOBEIR_CACHE:
        _NANOBEIR_CACHE["queries"] = load_dataset(
            "sentence-transformers/NanoBEIR-en", "queries", download_mode="reuse_cache_if_exists"
        )
        _NANOBEIR_CACHE["corpus"] = load_dataset(
            "sentence-transformers/NanoBEIR-en", "corpus", download_mode="reuse_cache_if_exists"
        )
        _NANOBEIR_CACHE["qrels"] = load_dataset(
            "sentence-transformers/NanoBEIR-en", "qrels", download_mode="reuse_cache_if_exists"
        )

    queries_ds = _NANOBEIR_CACHE["queries"][subset]
    corpus_ds = _NANOBEIR_CACHE["corpus"][subset]
    qrels_ds = _NANOBEIR_CACHE["qrels"][subset]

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
    row_max = scores.amax(dim=1, keepdim=True).clamp(min=1e-6)
    return scores / row_max


def evaluate_subset_modes(
    embedder,
    queries: dict[str, str],
    corpus: dict[str, str],
    qrels: dict[str, dict[str, float]],
    dims: list[int],
    query_prefix: str = "",
    hybrid_alpha: float = 0.85,
    eval_quantized_and_compressed: bool = True,
) -> dict[str, dict[str, float]]:
    q_ids = list(queries.keys())
    c_ids = list(corpus.keys())
    q_texts = [f"{query_prefix}{queries[k]}" for k in q_ids]
    c_texts = [corpus[k] for k in c_ids]

    results: dict[str, dict[str, float]] = {}
    latencies_ms: list[float] = []

    is_ria = isinstance(embedder, RIAEmbedder)
    precs = ["fp32", "int8", "binary"] if eval_quantized_and_compressed else ["fp32"]

    if is_ria:
        has_lexical = getattr(embedder.model.encoder, "lexical_head", None) is not None
        eval_max_len = min(512, embedder.max_length)
        batch_sz = 32

        def _encode_base(texts_list: list[str], compression_ratio: float, want_lex: bool, desc: str):
            embs: list[torch.Tensor] = []
            lex_list: list[dict[int, float]] = []
            with torch.no_grad():
                for start in tqdm(range(0, len(texts_list), batch_sz), desc=desc, leave=False):
                    chunk = texts_list[start : start + batch_sz]
                    tok = embedder.tokenizer(
                        chunk, padding=True, truncation=True, max_length=eval_max_len, return_tensors="pt"
                    )
                    out = embedder.model(
                        tok["input_ids"].to(embedder.device),
                        tok["attention_mask"].to(embedder.device),
                        compression_ratio=compression_ratio,
                        output_dim=None,
                        precision="fp32",
                        return_lexical=want_lex,
                    )
                    embs.append(out["base_embeddings"].cpu())
                    if want_lex and "lexical_weights" in out:
                        lex_list.extend(out["lexical_weights"])
                    del tok, out
                    if hasattr(torch.cuda, "empty_cache"):
                        torch.cuda.empty_cache()
            return torch.cat(embs, dim=0), lex_list

        # 1. Single forward pass for queries and corpus at rho=1.0 (+ lexical if present)
        q_base, q_lex = _encode_base(q_texts, 1.0, has_lexical, "queries")
        t0 = time.perf_counter()
        c_base, c_lex = _encode_base(c_texts, 1.0, has_lexical, "corpus rho=1.0")
        latencies_ms.append((time.perf_counter() - t0) * 1000.0 / max(1, len(c_texts)))

        # 2. Slice & quantize in-memory across all (dim, prec) combinations
        for dim in dims:
            q_fp32 = embedder.model.matryoshka.slice_and_normalize(q_base, dim)
            c_fp32 = embedder.model.matryoshka.slice_and_normalize(c_base, dim)
            for prec in precs:
                q_vecs = embedder.model.quantizer(q_fp32, precision=prec)
                c_vecs = embedder.model.quantizer(c_fp32, precision=prec)
                scores = embedder.similarity(q_vecs, c_vecs)
                top = torch.topk(scores, k=min(10, len(c_ids)), dim=1).indices.tolist()
                rankings = {qid: [c_ids[i] for i in row] for qid, row in zip(q_ids, top)}
                results[f"dense_{prec}_{dim}d_rho1.0"] = evaluate_retrieval_suite(rankings, qrels)

        # 3. Single forward pass for rho=0.5 compressed corpus, then slice all dims
        if eval_quantized_and_compressed:
            t0 = time.perf_counter()
            c_comp_base, _ = _encode_base(c_texts, 0.5, False, "corpus rho=0.5")
            latencies_ms.append((time.perf_counter() - t0) * 1000.0 / max(1, len(c_texts)))
            for dim in dims:
                q_fp32 = embedder.model.matryoshka.slice_and_normalize(q_base, dim)
                c_comp = embedder.model.matryoshka.slice_and_normalize(c_comp_base, dim)
                scores_comp = embedder.similarity(q_fp32, c_comp)
                top_comp = torch.topk(scores_comp, k=min(10, len(c_ids)), dim=1).indices.tolist()
                rankings_comp = {qid: [c_ids[i] for i in row] for qid, row in zip(q_ids, top_comp)}
                results[f"dense_fp32_{dim}d_rho0.5"] = evaluate_retrieval_suite(rankings_comp, qrels)

        # 4. Hybrid dense + lexical using already-computed embeddings & lexical weights
        if has_lexical and q_lex and c_lex:
            q_hyb = embedder.model.matryoshka.slice_and_normalize(q_base, dims[0])
            c_hyb = embedder.model.matryoshka.slice_and_normalize(c_base, dims[0])
            s_dense = embedder.similarity(q_hyb, c_hyb)
            s_lex = _lexical_score_matrix(q_lex, c_lex)
            s_hyb = hybrid_alpha * s_dense + (1.0 - hybrid_alpha) * s_lex
            top_h = torch.topk(s_hyb, k=min(10, len(c_ids)), dim=1).indices.tolist()
            rankings_h = {qid: [c_ids[i] for i in row] for qid, row in zip(q_ids, top_h)}
            results[f"hybrid_{dims[0]}d"] = evaluate_retrieval_suite(rankings_h, qrels)
    else:
        for dim in dims:
            for prec in precs:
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
                results[f"dense_{prec}_{dim}d_rho1.0"] = evaluate_retrieval_suite(rankings, qrels)

    results["_efficiency"] = {
        "p50_ms_per_doc": float(sorted(latencies_ms)[len(latencies_ms) // 2]),
        "peak_rss_mb": float(measure_rss_mb()),
    }
    return results


def _macro_for_keys(per_subset: dict[str, dict], subset_keys: list[str], mode_keys: list[str]) -> dict[str, dict[str, float]]:
    if not subset_keys:
        return {}
    out: dict[str, dict[str, float]] = {}
    metric_names = list(next(iter(per_subset.values()))[mode_keys[0]].keys()) if mode_keys else []
    for mk in mode_keys:
        out[mk] = {
            metric: sum(per_subset[sub][mk][metric] for sub in subset_keys) / len(subset_keys)
            for metric in metric_names
        }
    out["_efficiency"] = {
        "mean_p50_ms_per_doc": sum(per_subset[s]["_efficiency"]["p50_ms_per_doc"] for s in subset_keys) / len(subset_keys),
        "max_peak_rss_mb": max(per_subset[s]["_efficiency"]["peak_rss_mb"] for s in subset_keys),
    }
    return out


def summarize_across_subsets(per_subset: dict[str, dict]) -> dict[str, dict]:
    """Compute macro-average across all 13 subsets and zero-shot 12 subsets (excluding NanoNQ)."""
    mode_keys = [k for k in next(iter(per_subset.values())).keys() if k != "_efficiency"]
    all_keys = list(per_subset.keys())
    zeroshot_keys = [k for k in all_keys if k != "NanoNQ"]
    return {
        "mean_all_13": _macro_for_keys(per_subset, all_keys, mode_keys),
        "mean_zeroshot_12": _macro_for_keys(per_subset, zeroshot_keys, mode_keys),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="NanoBEIR-en sanity & baseline harness.")
    parser.add_argument("--models", nargs="+", default=["BAAI/bge-small-en-v1.5"])
    parser.add_argument("--subsets", nargs="+", default=ALL_NANOBEIR_SUBSETS)
    parser.add_argument("--dims", nargs="+", type=int, default=[384])
    parser.add_argument("--query-prefix", default=None, help="Override query prefix")
    parser.add_argument("--fp32-only", action="store_true", help="Only evaluate FP32 full-dim for fast EXP-001")
    parser.add_argument("--smoke-synthetic", action="store_true")
    parser.add_argument("--max-docs", type=int, default=None)
    parser.add_argument("--output", default=None, help="Optional JSON output path")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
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

    report: dict[str, dict] = {}
    for m_name in args.models:
        p = Path(m_name)
        if p.exists() and (p / "ria_config.json").exists():
            embedder = RIAEmbedder.from_pretrained(p, device=args.device)
            prefix = args.query_prefix if args.query_prefix is not None else ""
        else:
            embedder = HFBaselineEmbedder(m_name, device=args.device)
            prefix = (
                args.query_prefix
                if args.query_prefix is not None
                else OFFICIAL_QUERY_PREFIXES.get(m_name, "")
            )

        per_subset = {}
        for sub in args.subsets:
            q, c, qr = load_nanobeir_subset(sub, max_docs=args.max_docs)
            print(f"[{m_name}] Evaluating {sub} ({len(q)} queries, {len(c)} docs)...", flush=True)
            per_subset[sub] = evaluate_subset_modes(
                embedder,
                q,
                c,
                qr,
                dims=args.dims,
                query_prefix=prefix,
                eval_quantized_and_compressed=not args.fp32_only,
            )
        report[m_name] = {
            "query_prefix": prefix,
            "macro_average": summarize_across_subsets(per_subset),
            "per_subset": per_subset,
        }

    out_json = json.dumps(report, indent=2)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(out_json, encoding="utf-8")
    print(json.dumps({m: report[m]["macro_average"] for m in report}, indent=2))


if __name__ == "__main__":
    main()
