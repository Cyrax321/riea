"""Budgeted Colab T4 (16GB VRAM) A/B Pilot & Overnight Training Runner.

Supports two controlled arms on identical pilot data (artifacts/pilot_100k):
- --mode vanilla : mmBERT-small, mean pooling, InfoNCE only, no ML-ATC, no LexicalHead, no SDQC/Decorr
- --mode riea    : Full riea-r1-small (MS-SWP, ATRR+SMRA, LexicalHead+LexicalInfoNCE, MRL-STE-QAT+SDQC+Decorr)
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
from pathlib import Path
import platform
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import datasets
import pandas as pd
import torch
from torch.utils.data import DataLoader
import transformers
from transformers import AutoTokenizer

from ria.data.collator import HashTokenizer, RetrievalCollator
from ria.data.datasets import RetrievalDataset, generate_synthetic_retrieval_dataset
from ria.evaluation.plotting import (
    plot_benchmark_comparison,
    plot_efficiency_vs_quality,
    plot_training_curves,
)
from ria.export.huggingface import assemble_release_bundle, upload_to_huggingface
from ria.export.variants import export_and_verify_variants
from ria.inference.embedder import RIAEmbedder
from ria.models.configuration import RIAConfig
from ria.models.ria_model import RIAModel
from ria.training.trainer import RIATrainer, StageConfig
from scripts.run_nanobeir_sanity import (
    ALL_NANOBEIR_SUBSETS,
    evaluate_subset_modes,
    load_nanobeir_subset,
    summarize_across_subsets,
)


def verify_t4_or_abort(allow_cpu: bool = False, dry_run: bool = False) -> dict[str, object]:
    """Fail fast if CUDA GPU is unavailable (unless --allow-cpu or --dry-run is set)."""
    has_cuda = torch.cuda.is_available()
    if not has_cuda and not allow_cpu and not dry_run:
        raise SystemExit(
            "ERROR: CUDA GPU is unavailable. In Google Colab, select Runtime -> Change runtime type -> T4 GPU "
            "(or pass --allow-cpu explicitly for local debugging)."
        )
    info: dict[str, object] = {
        "cuda_available": has_cuda,
        "device_name": torch.cuda.get_device_name(0) if has_cuda else "cpu",
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024.0**3), 2) if has_cuda else 0.0,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "datasets_version": datasets.__version__,
        "platform": platform.platform(),
    }
    if has_cuda:
        torch.backends.cudnn.benchmark = True
    return info


def build_dataloader(
    dataset: RetrievalDataset,
    batch_size: int,
    shuffle: bool,
    collator: RetrievalCollator,
    is_cuda: bool,
) -> DataLoader:
    """Create GPU-optimized DataLoader with pinned memory and safe worker fallback."""
    num_workers = min(4, os.cpu_count() or 2) if is_cuda else 0
    if num_workers > 0:
        try:
            return DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                collate_fn=collator,
                num_workers=num_workers,
                pin_memory=True,
                persistent_workers=True,
            )
        except Exception:
            pass
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collator,
        num_workers=0,
        pin_memory=is_cuda,
    )


def load_pilot_records(data_dir: Path, max_samples: int | None = None) -> tuple[list[dict], list[dict]]:
    train_pq = data_dir / "train_pairs.parquet"
    val_pq = data_dir / "val_pairs.parquet"
    if train_pq.exists() and val_pq.exists():
        train_df = pd.read_parquet(train_pq)
        val_df = pd.read_parquet(val_pq)
        if max_samples is not None:
            train_df = train_df.head(max_samples)
        return train_df.to_dict(orient="records"), val_df.to_dict(orient="records")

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
        cfg.pooling_mode = "salience_hybrid"
        cfg.use_ml_atc = True
        cfg.use_lexical_head = True
        cfg.use_teacher_projection = False
    return cfg


def _write_history_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({k for r in rows for k in r.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab T4 A/B Pilot & Overnight Training Runner.")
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
    parser.add_argument("--save-every-steps", type=int, default=250)
    parser.add_argument("--early-stopping-patience", type=int, default=0)
    parser.add_argument("--output-dir", default="/content/drive/MyDrive/riea_checkpoints")
    parser.add_argument("--sync-dir", default=None, help="Optional remote persistence dir (e.g. Drive)")
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--eval-nanobeir", action="store_true")
    parser.add_argument("--max-docs", type=int, default=None, help="Optional cap on corpus docs per NanoBEIR subset (for fast CPU eval)")
    parser.add_argument("--export-variants", action="store_true")
    parser.add_argument("--hf-repo-id", default=None)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Offline 1-step synthetic smoke test")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training; load model from --resume-from checkpoint and run eval/export/upload only.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    hw_info = verify_t4_or_abort(allow_cpu=args.allow_cpu, dry_run=args.dry_run)
    t_start = time.perf_counter()

    cfg = build_arm_config(args.variant, args.mode, dry_run=args.dry_run)
    arm_dir = "arm_a_vanilla" if args.mode == "vanilla" else "arm_b_riea"
    out_dir = Path(args.output_dir) / arm_dir
    logs_dir = out_dir / "logs"
    exp_dir = out_dir / "experiments"
    eval_dir = out_dir / "evaluation"
    plots_dir = out_dir / "plots"
    for d in (out_dir, logs_dir, exp_dir, eval_dir, plots_dir):
        d.mkdir(parents=True, exist_ok=True)
    (exp_dir / "hardware_info.json").write_text(json.dumps(hw_info, indent=2), encoding="utf-8")

    if args.dry_run:
        tokenizer = HashTokenizer(vocab_size=cfg.vocab_size, max_length=64)
        model = RIAModel(cfg, init_from_pretrained=False)
        train_recs = generate_synthetic_retrieval_dataset(num_samples=16, teacher_dim=cfg.teacher_dim, seed=42)
        val_recs = generate_synthetic_retrieval_dataset(num_samples=8, teacher_dim=cfg.teacher_dim, seed=99)
        max_len = 64
    elif args.eval_only:
        prev_verbosity = transformers.logging.get_verbosity()
        transformers.logging.set_verbosity_error()
        tokenizer = AutoTokenizer.from_pretrained(cfg.backbone_name_or_path)
        transformers.logging.set_verbosity(prev_verbosity)
        ckpt_dir = Path(args.resume_from) if args.resume_from else None
        if ckpt_dir is None or not ckpt_dir.exists():
            search_roots = [out_dir]
            if args.sync_dir:
                search_roots.append(Path(args.sync_dir) / arm_dir)
            for root in search_roots:
                for st in ("stage4_mrl_qat", "stage3_long_context", "stage2_contrastive"):
                    for sub in ("best", "latest"):
                        cand = root / st / sub
                        if cand.exists() and (cand / "ria_config.json").exists():
                            ckpt_dir = cand
                            break
                    if ckpt_dir is not None and ckpt_dir.exists():
                        break
                if ckpt_dir is not None and ckpt_dir.exists():
                    break
        if ckpt_dir is None or not ckpt_dir.exists():
            raise SystemExit(
                f"ERROR: --eval-only could not find a trained checkpoint in {out_dir}. Pass --resume-from <path>."
            )
        model = RIAModel.from_pretrained(ckpt_dir, init_backbone=False)
        print(f"Loaded trained checkpoint for eval/export: {ckpt_dir}", flush=True)
        train_recs, val_recs = [], []
        max_len = args.max_seq_length
    else:
        prev_verbosity = transformers.logging.get_verbosity()
        transformers.logging.set_verbosity_error()
        tokenizer = AutoTokenizer.from_pretrained(cfg.backbone_name_or_path)
        model = RIAModel(cfg, init_from_pretrained=True)
        transformers.logging.set_verbosity(prev_verbosity)
        print(f"Loaded backbone: {cfg.backbone_name_or_path} ({cfg.model_name})", flush=True)
        train_recs, val_recs = load_pilot_records(Path(args.data_dir), max_samples=args.max_samples)
        max_len = args.max_seq_length
        print(f"Dataset loaded: {len(train_recs)} train pairs, {len(val_recs)} val pairs", flush=True)
        if train_recs:
            print(f"Sample query: {train_recs[0]['query'][:120]}", flush=True)
            print(f"Sample doc  : {train_recs[0]['positive'][:120]}", flush=True)

    is_cuda = bool(hw_info["cuda_available"])
    if not args.eval_only:
        train_ds = RetrievalDataset(train_recs, commercial_only=True, teacher_cache_dir=args.teacher_cache_dir)
        val_ds = RetrievalDataset(val_recs, commercial_only=True, teacher_cache_dir=args.teacher_cache_dir)

        collator = RetrievalCollator(tokenizer, max_length=max_len)
        train_loader = build_dataloader(train_ds, args.batch_size, True, collator, is_cuda)
        val_loader = build_dataloader(val_ds, args.batch_size, False, collator, is_cuda)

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

    def _sync_cb(ckpt_path: Path) -> None:
        if args.sync_dir:
            rel = ckpt_path.relative_to(out_dir) if ckpt_path.is_relative_to(out_dir) else ckpt_path.name
            shutil.copytree(ckpt_path, Path(args.sync_dir) / arm_dir / rel, dirs_exist_ok=True)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    stage_results: list[dict] = []
    all_epoch_history: list[dict] = []
    all_step_history: list[dict] = []
    trainer = None
    if not args.eval_only:
        for idx, (stage_name, stage_epochs) in enumerate(stage_plan):
            stage_cfg = StageConfig(
                stage=stage_name,
                epochs=stage_epochs,
                lr=args.lr,
                grad_accum_steps=1 if args.dry_run else args.grad_accum_steps,
                use_amp_fp16=is_cuda and not args.dry_run,
                gradient_checkpointing=is_cuda and not args.dry_run,
                decorr_weight=0.0 if args.mode == "vanilla" else cfg.decorr_weight,
                lexical_infonce_weight=0.0 if args.mode == "vanilla" else 0.1,
                lexical_sparsity_weight=0.0 if args.mode == "vanilla" else cfg.lexical_sparsity_weight,
                save_every_steps=args.save_every_steps,
                early_stopping_patience=args.early_stopping_patience,
            )
            trainer = RIATrainer(
                model=model,
                stage_config=stage_cfg,
                output_dir=out_dir,
                on_checkpoint_saved=_sync_cb if args.sync_dir else None,
            )
            res = trainer.train(
                train_loader,
                val_loader=val_loader,
                resume_from=args.resume_from if idx == 0 else None,
            )
            for h in res["history"]:
                all_epoch_history.append({"stage": stage_name, **h})
            for s in res["step_history"]:
                all_step_history.append({"stage": stage_name, **s})

            last_hist = res["history"][-1] if res["history"] else {}
            stage_results.append({
                "stage": stage_name,
                "epochs": stage_epochs,
                "checkpoint_dir": res["checkpoint_dir"],
                "best_checkpoint_dir": res["best_checkpoint_dir"],
                "best_val_loss": res["best_val_loss"],
                "stopped_early": res["stopped_early"],
                "train_loss": last_hist.get("train_loss"),
                "val_loss": last_hist.get("val_loss"),
                "amp_skipped_steps": last_hist.get("amp_skipped_steps", 0),
                "grad_scale": last_hist.get("grad_scale", 1.0),
            })

        (logs_dir / "train_history.json").write_text(json.dumps(all_epoch_history, indent=2), encoding="utf-8")
        _write_history_csv(all_epoch_history, logs_dir / "train_history.csv")
        if all_step_history:
            _write_history_csv(all_step_history, logs_dir / "step_history.csv")
        plot_training_curves(all_epoch_history, plots_dir / "training_curves.png")

    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024.0 * 1024.0) if torch.cuda.is_available() else 0.0
    )
    final_stage = stage_results[-1] if stage_results else {
        "checkpoint_dir": str(ckpt_dir),
        "best_checkpoint_dir": str(ckpt_dir),
        "best_val_loss": None,
        "train_loss": None,
        "val_loss": None,
        "grad_scale": 1.0,
    }
    summary: dict = {
        "mode": args.mode,
        "variant": args.variant,
        "stage": args.stage,
        "output_dir": str(out_dir),
        "duration_sec": round(time.perf_counter() - t_start, 2),
        "stages": stage_results,
        "checkpoint_dir": final_stage["checkpoint_dir"],
        "best_val_loss": final_stage["best_val_loss"],
        "train_loss": final_stage["train_loss"],
        "val_loss": final_stage["val_loss"],
        "amp_skipped_steps": sum(s["amp_skipped_steps"] for s in stage_results),
        "grad_scale": final_stage["grad_scale"],
        "peak_vram_mb": round(peak_vram_mb, 2),
    }

    if args.eval_nanobeir and not args.dry_run:
        # Free training optimizer/grad state before evaluation to reclaim VRAM.
        import gc
        eval_device = str(trainer.device) if trainer is not None else ("cuda" if is_cuda else "cpu")
        if trainer is not None:
            del trainer  # release optimizer, AMP scaler, grad buffers
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        model.to(eval_device)
        model.eval()
        embedder = RIAEmbedder(model, tokenizer, device=eval_device)
        per_sub = {}
        total_subs = len(ALL_NANOBEIR_SUBSETS)
        for sub_idx, sub in enumerate(ALL_NANOBEIR_SUBSETS, 1):
            t_sub = time.perf_counter()
            q, c, qr = load_nanobeir_subset(sub, max_docs=args.max_docs)
            print(f"[{sub_idx}/{total_subs}] Evaluating {sub} ({len(q)} queries, {len(c)} docs) on {eval_device}...", flush=True)
            per_sub[sub] = evaluate_subset_modes(
                embedder, q, c, qr, dims=[cfg.hidden_size, 128] if args.mode == "riea" else [cfg.hidden_size]
            )
            ndcg = per_sub[sub].get(f"dense_fp32_{cfg.hidden_size}d_rho1.0", {}).get("NDCG@10", 0.0)
            print(f"    -> {sub} done in {time.perf_counter() - t_sub:.1f}s | NDCG@10={ndcg:.4f}", flush=True)
        macro = summarize_across_subsets(per_sub)
        summary["nanobeir_macro"] = macro
        (eval_dir / "nanobeir_report.json").write_text(json.dumps(macro, indent=2), encoding="utf-8")
        mean_13 = macro.get("mean_all_13", {})
        plot_scores = {k: v for k, v in mean_13.items() if k != "_efficiency"}
        if plot_scores:
            plot_benchmark_comparison(plot_scores, plots_dir / "benchmark_comparison.png")

    variant_report = None
    if args.export_variants:
        variant_report = export_and_verify_variants(model, tokenizer, out_dir / "variants", seq_len=32 if args.dry_run else 128)
        summary["variants"] = variant_report
        plot_efficiency_vs_quality(variant_report, plots_dir / "efficiency_vs_quality.png")

    if args.hf_repo_id and not args.dry_run:
        bundle_dir = assemble_release_bundle(
            out_dir / "hf_bundle",
            model=model,
            tokenizer=tokenizer,
            repo_id=args.hf_repo_id,
            variants_dir=out_dir / "variants",
            eval_dir=eval_dir,
            logs_dir=logs_dir,
            experiments_dir=exp_dir,
            plots_dir=plots_dir,
            best_checkpoint_dir=final_stage["best_checkpoint_dir"],
            eval_summary=summary.get("nanobeir_macro", {}).get("mean_zeroshot_12"),
            variant_report=variant_report,
        )
        summary["hf_url"] = upload_to_huggingface(bundle_dir, repo_id=args.hf_repo_id)

    (out_dir / f"{args.stage}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
