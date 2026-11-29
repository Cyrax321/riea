"""Hugging Face Hub packaging, model card generation, and secure release publishing."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
from typing import Any

from ria.models.ria_model import RIAModel


MODEL_CARD_TEMPLATE = """---
license: agpl-3.0
language:
- multilingual
tags:
- retrieval
- embeddings
- matryoshka
- quantization
- mmbert
- onnx
library_name: ria
---

# {model_name}

**Riea (`{model_name}`)** is an open-weight, CPU-first, multilingual, long-context semantic retrieval model initialized from `{backbone}` and released under **GNU AGPL-3.0**.

## 1. Architecture & Research Contributions

1. **Mid-Layer Adaptive Token Compression (`ATRR + SMRA`):** Compresses sequences after layer {compression_layer} using learned salience + local surprise scoring and linear-time block-local Soft-Merge Residual Absorption (`O(L * B_d)`), with decoupled RoPE `position_ids` and contiguous compressed-index sliding-window attention.
2. **Multi-Scale Salience-Weighted Pooling (`MS-SWP`) & Sparse Lexical Head:** Combines mean and learned attention pooling with a `ReLU(Linear)` lexical head trained via `LexicalInfoNCELoss`.
3. **Dual-Geometry Knowledge Distillation:** Joint embedding alignment and similarity-matrix KL divergence.
4. **Joint Matryoshka & Self-Distilled Quantization (`MRL-STE-QAT + SDQC`):** Nested `{dims}` dimensions trained in FP32, per-vector absmax INT8-STE, and 1-bit Binary-STE with bit decorrelation.

## 2. Quickstart

```python
from ria import RIAEmbedder

model = RIAEmbedder.from_pretrained("{repo_id}")
query_vec = model.encode_query("How does adaptive token compression work?", output_dim=256)
doc_vecs = model.encode_documents(
    ["Mid-layer compression retains high-salience entities after layer 6."],
    output_dim=256,
    compression_ratio=0.5,
    precision="int8",
)
scores = model.similarity(query_vec, doc_vecs)
```

## 3. Training Methodology & Dataset Governance

- **Curriculum:** Stage 1 Alignment -> Stage 2 Contrastive + Lexical -> Stage 3 Long-Context Asymmetric Compression -> Stage 4 `MRL-STE-QAT + SDQC + Bit Decorrelation`.
- **Commercial-Safe Data:** Trained exclusively on permissive datasets (`apache-2.0`, `mit`, `bsd-*`, `cc-by-*`, `cc-by-sa-*`, `cc0-1.0`, `odc-by`), explicitly excluding MS MARCO / mMARCO and deduplicated against all 13 `NanoBEIR-en` subsets (`0` overlap).

## 4. Evaluation & Model Variants

{evaluation_section}

{variants_section}

## 5. Known Limitations & Hardware Requirements

- Trained on budgeted single-GPU (NVIDIA T4 16 GB) pilot/staged runs; full multilingual MTEB/MIRACL coverage depends on the published training stage.
- Inference runs on CPU, Apple Silicon, or CUDA GPUs; ONNX FP32 and INT8 variants are provided for CPU deployment.

## 6. License

Released under the **GNU Affero General Public License v3.0 (AGPL-3.0)**.
"""


def _format_mode_label(mode: str, model_slug: str = "riea-r1-small") -> str:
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


def _format_eval_markdown(
    eval_summary: dict[str, Any] | None,
    model_slug: str = "riea-r1-small",
) -> str:
    if not eval_summary:
        return "*Pending evaluation report (`evaluation/eval_report.json`).*"
    # If nested dict of {mode: {metric: float}} (e.g. NanoBEIR macro summary), render a multi-column table.
    metric_rows = {
        k: v for k, v in eval_summary.items()
        if isinstance(v, dict) and k != "_efficiency" and any(isinstance(m, (int, float)) for m in v.values())
    }
    if metric_rows:
        cols: list[str] = []
        for v in metric_rows.values():
            for m in v.keys():
                if m not in cols:
                    cols.append(m)
        header = "| Model / Mode | " + " | ".join(cols) + " |"
        sep = "| :--- | " + " | ".join([":---:"] * len(cols)) + " |"
        lines = [header, sep]
        for mode, metrics in metric_rows.items():
            vals = " | ".join(
                f"{metrics[c]:.4f}" if isinstance(metrics.get(c), (int, float)) else "-"
                for c in cols
            )
            label = _format_mode_label(mode, model_slug=model_slug)
            lines.append(f"| `{label}` | {vals} |")
        eff = eval_summary.get("_efficiency")
        if isinstance(eff, dict) and eff:
            eff_str = ", ".join(
                f"`{k}`: `{v:.2f}`" if isinstance(v, float) else f"`{k}`: `{v}`"
                for k, v in eff.items()
            )
            lines.append("")
            lines.append(f"**Efficiency:** {eff_str}")
        return "\n".join(lines)

    lines = ["| Metric / Split | Value |", "| :--- | :--- |"]
    for k, v in eval_summary.items():
        if isinstance(v, float):
            lines.append(f"| `{k}` | `{v:.4f}` |")
        elif isinstance(v, dict):
            lines.append(f"| `{k}` | `{json.dumps(v)}` |")
    return "\n".join(lines)


def _format_variants_markdown(
    variant_report: dict[str, Any] | None,
    model_slug: str = "riea-r1-small",
) -> str:
    if not variant_report:
        return "*No variant verification report attached.*"
    lines = [
        "| Variant | Size (MB) | CPU p50 (ms) | Cosine vs. FP32 | Finite |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for name, info in variant_report.items():
        display_name = f"{model_slug}-fp32" if name == model_slug else name
        lines.append(
            f"| `{display_name}` | {info.get('size_mb', '-')} | {info.get('p50_ms', '-')} | "
            f"{info.get('cosine_vs_ref', '-')} | {info.get('finite', '-')} |"
        )
    return "\n".join(lines)


def prepare_huggingface_repo(
    model: RIAModel,
    output_dir: str | Path,
    tokenizer=None,
    repo_id: str = "Cyrax321/riea-r1-small",
    eval_summary: dict[str, Any] | None = None,
    variant_report: dict[str, Any] | None = None,
) -> Path:
    """Save safetensors weights, config, optional tokenizer, and README.md model card."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)

    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(out)

    slug = (model.config.model_name or "riea-r1-small").strip().replace(" ", "-")
    card = MODEL_CARD_TEMPLATE.format(
        model_name=model.config.model_name,
        backbone=model.config.backbone_name_or_path or "jhu-clsp/mmBERT-small",
        compression_layer=model.config.compression_layer,
        dims=model.config.matryoshka_dims,
        repo_id=repo_id,
        evaluation_section=_format_eval_markdown(eval_summary, model_slug=slug),
        variants_section=_format_variants_markdown(variant_report, model_slug=slug),
    )
    (out / "README.md").write_text(card, encoding="utf-8")
    return out


def assemble_release_bundle(
    bundle_dir: str | Path,
    model: RIAModel,
    tokenizer: Any,
    repo_id: str,
    variants_dir: str | Path | None = None,
    eval_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    experiments_dir: str | Path | None = None,
    plots_dir: str | Path | None = None,
    best_checkpoint_dir: str | Path | None = None,
    license_path: str | Path = "LICENSE",
    eval_summary: dict[str, Any] | None = None,
    variant_report: dict[str, Any] | None = None,
) -> Path:
    """Assemble standard HF repository layout with model, variants, eval, logs, and plots."""
    root = Path(bundle_dir)
    root.mkdir(parents=True, exist_ok=True)

    # Top-level HF standard files + model/
    prepare_huggingface_repo(
        model,
        root,
        tokenizer=tokenizer,
        repo_id=repo_id,
        eval_summary=eval_summary,
        variant_report=variant_report,
    )
    if variants_dir is not None and Path(variants_dir).exists():
        for sub in ("model", "fp16", "int8", "onnx", "tokenizer"):
            src = Path(variants_dir) / sub
            if src.exists():
                shutil.copytree(src, root / sub, dirs_exist_ok=True)
        ver_json = Path(variants_dir) / "variants_verification.json"
        if ver_json.exists():
            (root / "evaluation").mkdir(parents=True, exist_ok=True)
            shutil.copy2(ver_json, root / "evaluation" / "variants_verification.json")

    for name, src_dir in (
        ("evaluation", eval_dir),
        ("logs", logs_dir),
        ("experiments", experiments_dir),
        ("plots", plots_dir),
    ):
        if src_dir is not None and Path(src_dir).exists():
            shutil.copytree(src_dir, root / name, dirs_exist_ok=True)

    if best_checkpoint_dir is not None and Path(best_checkpoint_dir).exists():
        shutil.copytree(best_checkpoint_dir, root / "checkpoints" / "best", dirs_exist_ok=True)

    if Path(license_path).exists():
        shutil.copy2(license_path, root / "LICENSE")

    # Embed any generated charts directly into README.md so they render on Hugging Face.
    plots_out = root / "plots"
    if plots_out.exists():
        pngs = sorted(plots_out.glob("*.png"))
        if pngs:
            chart_lines = ["", "## 7. Training & Benchmark Diagrams", ""]
            for png in pngs:
                title = png.stem.replace("_", " ").title()
                chart_lines.append(f"### {title}")
                chart_lines.append(f"![{title}](plots/{png.name})")
                chart_lines.append("")
            readme_path = root / "README.md"
            readme_path.write_text(
                readme_path.read_text(encoding="utf-8") + "\n".join(chart_lines),
                encoding="utf-8",
            )

    return root


def upload_to_huggingface(
    repo_dir: str | Path,
    repo_id: str,
    private: bool = False,
    token: str | None = None,
) -> str:
    """Upload prepared repository directory to Hugging Face Hub using env/Colab secret token."""
    from huggingface_hub import HfApi

    resolved_token = token or os.environ.get("HF_TOKEN")
    if not resolved_token:
        raise RuntimeError(
            "HF_TOKEN is not set. Provide it via Colab Secrets (HF_TOKEN) or environment variables."
        )
    api = HfApi(token=resolved_token)
    api.create_repo(repo_id=repo_id, exist_ok=True, private=private)
    url = api.upload_folder(folder_path=str(repo_dir), repo_id=repo_id)
    return str(url)
