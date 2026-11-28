"""Offline teacher embedding cache script (Qwen3-Embedding-4B, 4-bit NF4 / FP16).

Precomputes L2-normalized float16 teacher embeddings in sorted-length batches
into sharded .npy + JSONL metadata files with per-shard checkpoint/resume.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F


def load_teacher(model_name: str, load_in_4bit: bool = False):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    kwargs: dict = {"device_map": "auto"} if load_in_4bit else {}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
    else:
        kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32

    model = AutoModel.from_pretrained(model_name, **kwargs).eval()
    if not load_in_4bit:
        model = model.to("cuda" if torch.cuda.is_available() else "cpu")
    return model, tokenizer


@torch.no_grad()
def encode_sorted_batches(
    texts: list[str],
    model,
    tokenizer,
    batch_size: int = 32,
    max_length: int = 2048,
) -> np.ndarray:
    """Sort by length for minimal padding, encode, L2-normalize, and restore order."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    sorted_texts = [texts[i] for i in order]
    embs_sorted: list[np.ndarray] = []

    device = next(model.parameters()).device
    for start in range(0, len(sorted_texts), batch_size):
        chunk = sorted_texts[start : start + batch_size]
        tok = tokenizer(
            chunk, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        ).to(device)
        out = model(**tok)
        mask = tok["attention_mask"].unsqueeze(-1).float()
        pooled = (out.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        normed = F.normalize(pooled, p=2, dim=-1)
        embs_sorted.append(normed.cpu().numpy().astype(np.float16))

    merged = np.concatenate(embs_sorted, axis=0) if embs_sorted else np.zeros((0, 0), dtype=np.float16)
    restored = np.empty_like(merged)
    for sorted_pos, orig_idx in enumerate(order):
        restored[orig_idx] = merged[sorted_pos]
    return restored


def run_cache(
    records: list[dict],
    output_dir: Path,
    shard_size: int = 10000,
    model_name: str = "Qwen/Qwen3-Embedding-4B",
    load_in_4bit: bool = False,
    batch_size: int = 32,
    max_length: int = 2048,
    dry_run: bool = False,
) -> list[Path]:
    """Cache teacher embeddings into sharded .npy + metadata JSONL with shard resume."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if not dry_run:
        model, tokenizer = load_teacher(model_name, load_in_4bit=load_in_4bit)
    else:
        model, tokenizer = None, None

    shard_paths: list[Path] = []
    for shard_idx, start in enumerate(range(0, len(records), shard_size)):
        shard_npy = output_dir / f"shard_{shard_idx:05d}.npy"
        shard_meta = output_dir / f"shard_{shard_idx:05d}_meta.jsonl"
        if shard_npy.exists() and shard_meta.exists():
            shard_paths.append(shard_npy)
            continue

        chunk = records[start : start + shard_size]
        texts = [r.get("text") or r.get("query") or "" for r in chunk]

        if dry_run:
            rng = np.random.default_rng(42 + shard_idx)
            vecs = rng.standard_normal((len(texts), 2560)).astype(np.float32)
            norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
            embs = (vecs / np.clip(norms, 1e-8, None)).astype(np.float16)
        else:
            embs = encode_sorted_batches(
                texts, model, tokenizer, batch_size=batch_size, max_length=max_length
            )

        np.save(shard_npy, embs)
        with shard_meta.open("w", encoding="utf-8") as f:
            for local_idx, r in enumerate(chunk):
                meta = {"id": r.get("id", start + local_idx), "shard": shard_idx, "row": local_idx}
                f.write(json.dumps(meta) + "\n")
        shard_paths.append(shard_npy)

    return shard_paths


def benchmark_teachers(num_passages: int = 500, batch_size: int = 16, max_length: int = 512) -> dict:
    """Time 500 passages of Qwen3-Embedding-4B (4-bit NF4) vs Qwen3-Embedding-0.6B (FP16)."""
    passages = [
        f"Semantic retrieval passage {i}: adaptive token compression preserves salient entities."
        for i in range(num_passages)
    ]
    report = {}
    configs = [
        ("Qwen/Qwen3-Embedding-0.6B", False),
        ("Qwen/Qwen3-Embedding-4B", torch.cuda.is_available()),
    ]
    for model_name, use_4bit in configs:
        t_load0 = time.perf_counter()
        model, tok = load_teacher(model_name, load_in_4bit=use_4bit)
        load_s = time.perf_counter() - t_load0

        # Warmup 1 batch
        _ = encode_sorted_batches(passages[:batch_size], model, tok, batch_size=batch_size, max_length=max_length)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = encode_sorted_batches(passages, model, tok, batch_size=batch_size, max_length=max_length)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - t0
        sec_per_passage = elapsed_s / float(num_passages)
        report[model_name] = {
            "load_in_4bit": use_4bit,
            "load_time_s": round(load_s, 2),
            "encode_500_s": round(elapsed_s, 2),
            "passages_per_sec": round(num_passages / max(1e-6, elapsed_s), 2),
            "est_100k_hours": round((sec_per_passage * 100_000) / 3600.0, 2),
            "est_1m_hours": round((sec_per_passage * 1_000_000) / 3600.0, 2),
        }
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache offline teacher embeddings.")
    parser.add_argument("--input", default=None, help="Input JSONL with id/text or query")
    parser.add_argument("--output-dir", default="data_cache/teacher_4b")
    parser.add_argument("--model", default="Qwen/Qwen3-Embedding-4B")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--shard-size", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--dry-run", action="store_true", help="Run synthetic dry-run without GPU/download")
    parser.add_argument("--benchmark-teacher", action="store_true", help="Time 500 passages of 4B NF4 vs 0.6B FP16")
    args = parser.parse_args()

    if args.benchmark_teacher:
        print(json.dumps(benchmark_teachers(batch_size=min(args.batch_size, 16)), indent=2))
        return

    if args.dry_run:
        records = [{"id": f"doc_{i}", "text": f"Sample retrieval text {i}"} for i in range(16)]
    else:
        if not args.input:
            raise ValueError("--input JSONL is required unless --dry-run is set")
        records = [
            json.loads(line)
            for line in Path(args.input).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    shards = run_cache(
        records=records,
        output_dir=Path(args.output_dir),
        shard_size=args.shard_size,
        model_name=args.model,
        load_in_4bit=args.load_in_4bit,
        batch_size=args.batch_size,
        max_length=args.max_length,
        dry_run=args.dry_run,
    )
    print(json.dumps({"shards_written": [str(s) for s in shards], "num_records": len(records)}, indent=2))


if __name__ == "__main__":
    main()
