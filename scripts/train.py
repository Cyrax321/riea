"""Execute any of the 4 RIA training stages (or miniature synthetic end-to-end run)."""

from __future__ import annotations

import argparse
import json

from torch.utils.data import DataLoader

from ria.data.collator import HashTokenizer, RetrievalCollator
from ria.data.datasets import RetrievalDataset, generate_synthetic_retrieval_dataset
from ria.models.configuration import RIAConfig
from ria.models.ria_model import RIAModel
from ria.training.trainer import RIATrainer, StageConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RIA model.")
    parser.add_argument(
        "--stage",
        default="stage2_contrastive",
        choices=[
            "stage1_alignment",
            "stage2_contrastive",
            "stage3_long_context",
            "stage4_mrl_qat",
        ],
    )
    parser.add_argument("--mini-synthetic", action="store_true")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--output-dir", default="checkpoints/run")
    parser.add_argument("--resume-from", default=None)
    args = parser.parse_args()

    if args.mini_synthetic:
        cfg = RIAConfig.mini_test()
        model = RIAModel(cfg, init_from_pretrained=False)
        tokenizer = HashTokenizer(vocab_size=cfg.vocab_size, max_length=128)
        train_records = generate_synthetic_retrieval_dataset(num_samples=96, teacher_dim=cfg.teacher_dim, seed=42)
        val_records = generate_synthetic_retrieval_dataset(num_samples=24, teacher_dim=cfg.teacher_dim, seed=99)
    else:
        raise ValueError("Pass --mini-synthetic for local runs or configure a dataset path.")

    train_ds = RetrievalDataset(train_records, commercial_only=True)
    val_ds = RetrievalDataset(val_records, commercial_only=True)
    collator = RetrievalCollator(tokenizer, max_length=128)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collator)

    stage_cfg = StageConfig(stage=args.stage, epochs=args.epochs, lr=args.lr)
    trainer = RIATrainer(model=model, stage_config=stage_cfg, output_dir=args.output_dir)
    result = trainer.train(train_loader, val_loader=val_loader, resume_from=args.resume_from)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
