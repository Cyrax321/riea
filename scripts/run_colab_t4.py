"""Budgeted Colab T4 (16GB VRAM) A/B Pilot & Full Training Runner.

Supports two controlled arms on identical pilot data (artifacts/pilot_100k):
- --mode vanilla : mmBERT-small, mean pooling, InfoNCE only, no ML-ATC, no LexicalHead, no SDQC/Decorr
- --mode riea    : Full riea-r1-small (MS-SWP, ATRR+SMRA, LexicalHead+LexicalInfoNCE, MRL-STE-QAT+SDQC+Decorr)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets import load_dataset
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from ria.data.collator import HashTokenizer, RetrievalCollator
from ria.data.datasets import RetrievalDataset, generate_synthetic_retrieval_dataset
from ria.models.configuration import RIAConfig
from ria.models.ria_model import RIAModel
from ria.training.trainer import RIATrainer, StageConfig
from scripts.run_nanobeir_sanity import ALL_NANOBEIR_SUBSETS, evaluate_subset_modes, load_nanobeir_subset, summarize_across_subsets
from ria.inference.embedder import RIAEmbedder


def load_pilot_records(data_dir: Path, max_samples: int | None = None) -> tuple[list[dict], list[dict]]:
    train_pq = data_dir / "train_pairs.parquet"
    val_pq = data_dir / "val_pairs.parquet"
    if train_pq.exists() and val_pq.exists():
        train_df = pd.read_parquet(train_pq)
        val_df = pd.read_parquet(val_pq)
        if max_samples is not None:
            train_df = train_df.head(max_samples)
        return train_df.to_dict(orient="records"), val_df.to_dict(orient="records")

    # Fallback: stream directly from permissive embedding-training-data if Parquet not yet built
    from scripts.prepare_pilot_data import stream_pilot_pairs

    records = stream_pilot_pairs(limit=max_samples or 50000)
    split = max(1, int(0.98 * len(records)))
    return records[:split], records[split:]


def build_arm_config(variant: str, mode: str, dry_run: bool = False) -> RIAConfig:
    if dry_run:
        cfg = RIAConfig.mini_test()
    else:
        cfg = RIAConfig.small() if variant in {"small", "tiny"} else RIAConfig.core()

    if mode == "vanilla":
        cfg.model_name = f"{cfg.model_name}-vanilla"
        cfg.pooling_mode = "mean"
        cfg.use_ml_atc = False
        cfg.use_lexical_head = False
        cfg.lexical_sparsity_weight = 0.0
        cfg.use_matryoshka = False
        cfg.use_int8_qat = False
        cfg.use_binary_qat = False
        cfg.decorr_weight = 0.0
        cfg.use_teacher_projection = False
    else:
        cfg.model_name = f"{cfg.model_name}-riea"
        cfg.pooling_mode = "salience_hybrid"
        cfg.use_ml_atc = True
        cfg.use_lexical_head = True
        cfg.use_teacher_projection = False
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab T4 A/B Pilot & Training Runner.")
    parser.add_argument("--variant", default="small", choices=["small", "core", "tiny", "base"])
    parser.add_argument("--mode", default="riea", choices=["vanilla", "riea"])
    parser.add_argument(
        "--stage",
        default="stage2_contrastive",
        choices=["stage1_alignment", "stage2_contrastive", "stage3_long_context", "stage4_mrl_qat", "all_pilot"],
    )
    parser.add_argument("--data-dir", default="artifacts/pilot_100k")
    parser.add_argument("--teacher-cache-dir", default=None)
    parser.add_argument("--max-samples", type=int, default=50000)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum-steps", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--output-dir", default="/content/drive/MyDrive/riea_checkpoints")
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--eval-nanobeir", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Offline 1-step synthetic smoke test")
    args = parser.parse_args()

    cfg = build_arm_config(args.variant, args.mode, dry_run=args.dry_run)
    arm_dir = "arm_a_vanilla" if args.mode == "vanilla" else "arm_b_riea"
    out_dir = Path(args.output_dir) / arm_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        tokenizer = HashTokenizer(vocab_size=cfg.vocab_size, max_length=64)
        model = RIAModel(cfg, init_from_pretrained=False)
        train_recs = generate_synthetic_retrieval_dataset(num_samples=16, teacher_dim=cfg.teacher_dim, seed=42)
        val_recs = generate_synthetic_retrieval_dataset(num_samples=8, teacher_dim=cfg.teacher_dim, seed=99)
        max_len = 64
    else:
        tokenizer = AutoTokenizer.from_pretrained(cfg.backbone_name_or_path)
        model = RIAModel(cfg, init_from_pretrained=True)
        train_recs, val_recs = load_pilot_records(Path(args.data_dir), max_samples=args.max_samples)
        max_len = args.max_seq_length

    train_ds = RetrievalDataset(train_recs, commercial_only=True, teacher_cache_dir=args.teacher_cache_dir)
    val_ds = RetrievalDataset(val_recs, commercial_only=True, teacher_cache_dir=args.teacher_cache_dir)

    collator = RetrievalCollator(tokenizer, max_length=max_len)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collator)

    if args.stage == "all_pilot":
        if args.mode == "vanilla":
            stage_plan = [("stage2_contrastive", 3 if args.dry_run else 3 * args.epochs)]
        else:
            ep = 1 if args.dry_run else args.epochs
            stage_plan = [
                ("stage2_contrastive", ep),
                ("stage3_long_context", ep),
                ("stage4_mrl_qat", ep),
            ]
    else:
        stage_plan = [(args.stage, 1 if args.dry_run else args.epochs)]

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    stage_results: list[dict] = []
    for idx, (stage_name, stage_epochs) in enumerate(stage_plan):
        stage_cfg = StageConfig(
            stage=stage_name,
            epochs=stage_epochs,
            lr=args.lr,
            grad_accum_steps=1 if args.dry_run else args.grad_accum_steps,
            use_amp_fp16=not args.dry_run,
            gradient_checkpointing=not args.dry_run,
            decorr_weight=0.0 if args.mode == "vanilla" else cfg.decorr_weight,
            lexical_infonce_weight=0.0 if args.mode == "vanilla" else 0.1,
            lexical_sparsity_weight=0.0 if args.mode == "vanilla" else cfg.lexical_sparsity_weight,
        )
        trainer = RIATrainer(model=model, stage_config=stage_cfg, output_dir=out_dir)
        res = trainer.train(
            train_loader,
            val_loader=val_loader,
            resume_from=args.resume_from if idx == 0 else None,
        )
        last_hist = res["history"][-1] if res["history"] else {}
        stage_results.append({
            "stage": stage_name,
            "epochs": stage_epochs,
            "checkpoint_dir": res["checkpoint_dir"],
            "train_loss": last_hist.get("train_loss"),
            "val_loss": last_hist.get("val_loss"),
            "amp_skipped_steps": last_hist.get("amp_skipped_steps", 0),
            "grad_scale": last_hist.get("grad_scale", 1.0),
        })

    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024.0 * 1024.0) if torch.cuda.is_available() else 0.0
    )
    final_stage = stage_results[-1]
    summary = {
        "mode": args.mode,
        "variant": args.variant,
        "stage": args.stage,
        "output_dir": str(out_dir),
        "stages": stage_results,
        "checkpoint_dir": final_stage["checkpoint_dir"],
        "train_loss": final_stage["train_loss"],
        "val_loss": final_stage["val_loss"],
        "amp_skipped_steps": sum(s["amp_skipped_steps"] for s in stage_results),
        "grad_scale": final_stage["grad_scale"],
        "peak_vram_mb": round(peak_vram_mb, 2),
    }

    if args.eval_nanobeir and not args.dry_run:
        embedder = RIAEmbedder(model, tokenizer, device=str(trainer.device))
        per_sub = {}
        for sub in ALL_NANOBEIR_SUBSETS:
            q, c, qr = load_nanobeir_subset(sub)
            per_sub[sub] = evaluate_subset_modes(
                embedder, q, c, qr, dims=[cfg.hidden_size, 128] if args.mode == "riea" else [cfg.hidden_size]
            )
        summary["nanobeir_macro"] = summarize_across_subsets(per_sub)

    (out_dir / f"{args.stage}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
