"""Hugging Face Hub packaging, model card generation, and upload helpers."""

from __future__ import annotations

from pathlib import Path

from ria.models.ria_model import RIAModel


MODEL_CARD_TEMPLATE = """---
license: apache-2.0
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

**Retrieval Intelligence Agent (RIA)** is an open-weight, CPU-first, multilingual, long-context semantic retrieval model initialized from `{backbone}` and trained with:

1. **Mid-Layer Adaptive Token Compression (ML-ATC)** after layer {compression_layer}.
2. **Dual-Geometry Knowledge Distillation** (embedding-space alignment + similarity-matrix KL).
3. **Joint Matryoshka Representation Learning & Quantization-Aware Training (MRL-STE-QAT)** across dimensions `{dims}`.
4. **Positive-Aware Cross-Lingual Hard-Negative Mining (`TopK-PercPos`)**.

## Quickstart

```python
from ria import RIAEmbedder

model = RIAEmbedder.from_pretrained("YOUR_ORGANIZATION/{model_name}")
query_vector = model.encode_query("How does semantic retrieval work?")
document_vectors = model.encode_documents([
    "Semantic retrieval uses vector representations.",
    "Neural networks can learn contextual embeddings."
])
scores = model.similarity(query_vector, document_vectors)
```

## License

Apache 2.0 (commercial-safe training mixture excluding MS MARCO).
GNU Affero General Public License v3.0 (AGPL-3.0).
"""


def prepare_huggingface_repo(
    model: RIAModel,
    output_dir: str | Path,
    tokenizer=None,
) -> Path:
    """Save safetensors weights, config, optional tokenizer, and README.md model card."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)

    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(out)

    card = MODEL_CARD_TEMPLATE.format(
        model_name=model.config.model_name,
        backbone=model.config.backbone_name_or_path or "modernbert",
        compression_layer=model.config.compression_layer,
        dims=model.config.matryoshka_dims,
    )
    (out / "README.md").write_text(card, encoding="utf-8")
    return out


def upload_to_huggingface(
    repo_dir: str | Path,
    repo_id: str,
    private: bool = False,
) -> str:
    """Upload prepared repository directory to Hugging Face Hub."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, exist_ok=True, private=private)
    url = api.upload_folder(folder_path=str(repo_dir), repo_id=repo_id)
    return str(url)
