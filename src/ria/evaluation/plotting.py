"""Headless matplotlib charts for training curves, benchmarks, and variant efficiency."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_training_curves(
    history: list[dict[str, Any]],
    out_path: str | Path,
    title: str = "Riea Training & Validation Loss",
) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    steps = [h.get("global_step", idx + 1) for idx, h in enumerate(history)]
    train_losses = [h.get("train_loss", 0.0) for h in history]
    val_losses = [h["val_loss"] for h in history if "val_loss" in h]
    val_steps = [h.get("global_step", idx + 1) for idx, h in enumerate(history) if "val_loss" in h]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(steps, train_losses, marker="o", label="Train Loss", linewidth=2)
    if val_losses:
        ax.plot(val_steps, val_losses, marker="s", label="Val Loss", linewidth=2)
    ax.set_xlabel("Global Step")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_benchmark_comparison(
    model_scores: dict[str, dict[str, float]],
    out_path: str | Path,
    title: str = "NanoBEIR-en Retrieval Comparison",
) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    names = list(model_scores.keys())
    ndcgs = [model_scores[n].get("ndcg@10", 0.0) for n in names]
    recalls = [model_scores[n].get("recall@10", 0.0) for n in names]
    mrrs = [model_scores[n].get("mrr@10", 0.0) for n in names]

    x = list(range(len(names)))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar([i - w for i in x], ndcgs, width=w, label="NDCG@10")
    ax.bar(x, recalls, width=w, label="Recall@10")
    ax.bar([i + w for i in x], mrrs, width=w, label="MRR@10")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_efficiency_vs_quality(
    variant_report: dict[str, dict[str, Any]],
    out_path: str | Path,
    title: str = "Model Variants: Size vs. Cosine Fidelity",
) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    names = list(variant_report.keys())
    sizes = [variant_report[n].get("size_mb", 0.0) for n in names]
    cosines = [variant_report[n].get("cosine_vs_ref", 1.0) for n in names]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.scatter(sizes, cosines, s=90)
    for name, sx, cy in zip(names, sizes, cosines):
        ax.annotate(name, (sx, cy), textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set_xlabel("Artifact Size (MB)")
    ax.set_ylabel("Cosine Similarity vs. Reference FP32")
    ax.set_ylim(0.8, 1.02)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
