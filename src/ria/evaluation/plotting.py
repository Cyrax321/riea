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


def _format_mode_display_name(mode: str, model_slug: str = "riea-r1-small") -> str:
    """Format internal eval mode keys like dense_fp32_384d_rho1.0 with real model names."""
    if mode.startswith("dense_"):
        parts = mode.split("_")
        if len(parts) == 4:
            _, prec, dim, rho = parts
            return f"{model_slug}-{prec} ({dim}, {rho.replace('rho', 'rho=')})"
    if mode.startswith("hybrid_"):
        dim = mode.split("_", 1)[1]
        return f"{model_slug}-hybrid ({dim})"
    return mode


def plot_benchmark_comparison(
    model_scores: dict[str, dict[str, float]],
    out_path: str | Path,
    title: str = "NanoBEIR-en Retrieval Comparison",
    model_slug: str = "riea-r1-small",
) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw_names = list(model_scores.keys())
    names = [_format_mode_display_name(n, model_slug=model_slug) for n in raw_names]
    ndcgs = [model_scores[n].get("ndcg@10", 0.0) for n in raw_names]
    recalls = [model_scores[n].get("recall@10", 0.0) for n in raw_names]
    mrrs = [model_scores[n].get("mrr@10", 0.0) for n in raw_names]

    x = list(range(len(raw_names)))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.bar([i - w for i in x], ndcgs, width=w, label="NDCG@10")
    ax.bar(x, recalls, width=w, label="Recall@10")
    ax.bar([i + w for i in x], mrrs, width=w, label="MRR@10")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=26, ha="right", fontsize=8.5)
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
    raw_names = list(variant_report.keys())
    display_names = [
        f"{n}-fp32" if n == "riea-r1-small" else n
        for n in raw_names
    ]
    sizes = [float(variant_report[n].get("size_mb", 0.0)) for n in raw_names]
    cosines = [float(variant_report[n].get("cosine_vs_ref", 1.0)) for n in raw_names]

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    colors = [palette[i % len(palette)] for i in range(len(raw_names))]
    ax.scatter(sizes, cosines, s=110, c=colors, edgecolors="white", linewidths=1.0, zorder=3)

    # Sort by x so adjacent points get alternating vertical/horizontal label offsets.
    order = sorted(range(len(raw_names)), key=lambda i: (sizes[i], cosines[i]))
    offsets = [
        (12, 12),
        (-115, -28),
        (12, -24),
        (-130, 14),
        (-110, -48),
        (12, 24),
    ]
    for rank, idx in enumerate(order):
        dx, dy = offsets[rank % len(offsets)]
        # Keep top-row labels (cosine ~ 1.0) below y=1.0 if they'd go above the top border,
        # and bottom-row labels (cosine < 0.25) above their dot.
        if cosines[idx] > 0.96 and dy > 0:
            dy = -26 - (rank % 3) * 18
        if cosines[idx] < 0.25 and dy < 0:
            dy = 16
        ax.annotate(
            display_names[idx],
            (sizes[idx], cosines[idx]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.5,
            fontweight="medium",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cccccc", alpha=0.92),
            arrowprops=dict(arrowstyle="-", color="#666666", lw=0.8),
            zorder=4,
        )

    if sizes:
        min_s, max_s = min(sizes), max(sizes)
        span_s = max(50.0, max_s - min_s)
        ax.set_xlim(max(0.0, min_s - 0.14 * span_s), max_s + 0.24 * span_s)
    if cosines:
        min_c = min(cosines)
        y_low = max(-0.05, min_c - 0.14) if min_c < 0.78 else 0.78
        ax.set_ylim(y_low, 1.07)
    else:
        ax.set_ylim(0.0, 1.07)

    ax.set_xlabel("Artifact Size (MB)")
    ax.set_ylabel("Cosine Similarity vs. Reference FP32")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
