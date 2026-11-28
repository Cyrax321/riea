"""Budgeted Colab T4 (16GB VRAM) training launcher for RIA-Tiny-140M & RIA-Base-307M.

Streams commercial-safe data from Hugging Face, enables FP16 AMP + gradient
checkpointing, and saves checkpoints directly to Google Drive or local disk.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from ria.data.collator import RetrievalCollator
from ria.data.datasets import RetrievalDataset
from ria.models.configuration import RIAConfig
from ria.models.ria_model import RIAModel
from ria.training.trainer import RIATrainer, StageConfig


def stream_commercial_pairs(max_samples: int = 50000) -> list[dict]:
    """Stream commercial-safe retrieval pairs from quantized-retrieval-data."""
    ds = load_dataset(
        "sentence-transformers/quantized-retrieval-data",
        split="train",
        streaming=True,
    )
    records: list[dict] = []
    for row in ds:
        q = row.get("query") or row.get("anchor") or ""
        p = row.get("positive") or row.get("passage") or ""
        neg = row.get("negative")
        if not q or not p:
            continue
        records.append({
            "query": q,
            "positive": p,
            "negatives": [neg] if isinstance(neg, str) and neg else [],
            "license": "apache-2.0",
            "source": "sentence-transformers/quantized-retrieval-data",
        })
        if len(records) >= max_samples:
            break
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Budgeted Colab T4 training runner.")
    parser.add_argument("--variant", default="small", choices=["small", "core", "tiny", "base"])
    parser.add_argument(
        "--stage",
        default="stage2_contrastive",
        choices=["stage1_alignment", "stage2_contrastive", "stage3_long_context", "stage4_mrl_qat"],
    )
    parser.add_argument("--max-samples", type=int, default=50000)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum-steps", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--output-dir", default="/content/drive/MyDrive/ria_checkpoints")
    parser.add_argument("--resume-from", default=None)
    args = parser.parse_args()

    cfg = RIAConfig.small() if args.variant in {"small", "tiny"} else RIAConfig.core()
    cfg.use_teacher_projection = False

    print(f"Initializing {cfg.model_name} from {cfg.backbone_name_or_path}...")
    tokenizer = AutoTokenizer.from_pretrained(cfg.backbone_name_or_path)
    model = RIAModel(cfg, init_from_pretrained=True)

    print(f"Streaming up to {args.max_samples} commercial-safe pairs...")
    records = stream_commercial_pairs(max_samples=args.max_samples)
    split_idx = max(1, int(0.98 * len(records)))
    train_ds = RetrievalDataset(records[:split_idx], commercial_only=True)
    val_ds = RetrievalDataset(records[split_idx:], commercial_only=True)

    collator = RetrievalCollator(tokenizer, max_length=args.max_seq_length)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collator
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collator
    )

    stage_cfg = StageConfig(
        stage=args.stage,
        epochs=args.epochs,
        lr=args.lr,
        grad_accum_steps=args.grad_accum_steps,
        use_amp_fp16=True,
        gradient_checkpointing=True,
    )
    trainer = RIATrainer(model=model, stage_config=stage_cfg, output_dir=Path(args.output_dir))
    result = trainer.train(train_loader, val_loader=val_loader, resume_from=args.resume_from)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
