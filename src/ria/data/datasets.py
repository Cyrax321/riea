"""Dataset loading, Parquet I/O, and synthetic training dataset generation."""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any

import torch
from torch.utils.data import Dataset

from ria.data.deduplication import ContaminationAndDedupFilter
from ria.data.preprocessing import filter_commercial_records


SYNTHETIC_TOPICS = [
    ("semantic retrieval", "Dense vector search encodes queries and documents into embeddings.", "Stock market volatility rose during quarterly earnings."),
    ("multilingual encoder", "mmBERT supports over 1800 languages using a 256k vocabulary.", "Baking sourdough bread requires fermentation and steam."),
    ("token compression", "Mid-layer adaptive token compression reduces sequence length after layer 6.", "Classical music concerts feature string quartets."),
    ("matryoshka embeddings", "Matryoshka representation learning trains nested 768 to 128 dimensions.", "Solar panels convert sunlight into direct current."),
    ("quantization aware training", "Straight-through estimators enable INT8 and binary embedding training.", "Deep ocean trenches host bioluminescent organisms."),
    ("long context attention", "Alternating local and global RoPE attention scales to 8192 tokens.", "Marathon runners train aerobic endurance over months."),
    ("hard negative mining", "TopK-PercPos filters false negatives above 95 percent of positive score.", "Mountain glaciers retreat under warming temperatures."),
    ("knowledge distillation", "Dual-geometry distillation aligns both embeddings and similarity matrices.", "Ceramic pottery glazes vitrify inside high-temperature kilns."),
]


def generate_synthetic_retrieval_dataset(
    num_samples: int = 128,
    teacher_dim: int = 128,
    num_negatives: int = 2,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Create a deterministic synthetic retrieval dataset for pipeline validation."""
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)

    # Create distinct topic prototype vectors for teacher targets
    topic_vecs = torch.randn(len(SYNTHETIC_TOPICS), teacher_dim, generator=gen)
    topic_vecs = torch.nn.functional.normalize(topic_vecs, p=2, dim=-1)

    records: list[dict[str, Any]] = []
    for i in range(num_samples):
        t_idx = i % len(SYNTHETIC_TOPICS)
        q_kw, pos_base, neg_base = SYNTHETIC_TOPICS[t_idx]
        other_idx = (t_idx + 1 + (i % (len(SYNTHETIC_TOPICS) - 1))) % len(SYNTHETIC_TOPICS)
        _, other_pos, _ = SYNTHETIC_TOPICS[other_idx]

        q = f"Explain {q_kw} concept variant {i}"
        pos = f"{pos_base} Reference note {i} on {q_kw}."
        negs = [f"{neg_base} Distractor {i}.", f"{other_pos} Unrelated topic {i}."]
        negs = negs[:num_negatives]

        noise = 0.05 * torch.randn(teacher_dim, generator=gen)
        t_emb = torch.nn.functional.normalize(topic_vecs[t_idx] + noise, p=2, dim=-1)
        pos_emb = torch.nn.functional.normalize(topic_vecs[t_idx] + 0.05 * torch.randn(teacher_dim, generator=gen), p=2, dim=-1)

        records.append({
            "query": q,
            "positive": pos,
            "negatives": negs,
            "teacher_query_emb": t_emb.tolist(),
            "teacher_pos_emb": pos_emb.tolist(),
            "teacher_scores": [0.92] + [0.25] * len(negs),
            "license": "apache-2.0",
            "source": "synthetic-ria-test",
            "lang": "en",
        })
    return records


class RetrievalDataset(Dataset):
    """In-memory or JSONL-backed retrieval dataset for Stages 1-4.

    Optionally attaches precomputed teacher embeddings from disk shards
    (`teacher_cache_dir`) so Stage 1 & 2 training requires zero teacher VRAM.
    """

    def __init__(
        self,
        records: list[dict[str, Any]],
        commercial_only: bool = True,
        deduplicate: bool = False,
        eval_texts: list[str] | None = None,
        teacher_cache_dir: str | Path | None = None,
    ) -> None:
        filtered = filter_commercial_records(records, strict=commercial_only)
        if deduplicate:
            dedup = ContaminationAndDedupFilter(eval_texts=eval_texts or [])
            filtered = dedup.filter_records(filtered, check_near=False)
        self.records = filtered
        self.teacher_mmap = None
        if teacher_cache_dir is not None:
            import numpy as np

            emb_path = Path(teacher_cache_dir) / "teacher_embeddings.npy"
            if emb_path.exists():
                self.teacher_mmap = np.load(emb_path, mmap_mode="r")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = dict(self.records[idx])
        if self.teacher_mmap is not None and "teacher_idx" in item and "teacher_query_emb" not in item:
            t_idx = int(item["teacher_idx"])
            item["teacher_query_emb"] = self.teacher_mmap[t_idx].astype("float32").tolist()
        return item

    @classmethod
    def from_jsonl(cls, path: str | Path, **kwargs: Any) -> "RetrievalDataset":
        p = Path(path)
        records = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        return cls(records, **kwargs)
