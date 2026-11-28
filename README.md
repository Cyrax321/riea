# Riea — Multilingual Long-Context Retrieval Model Family
# Riea — Multilingual Long-Context Semantic Retrieval Models

**Riea** is an open-weight, CPU-first, multilingual, long-context semantic retrieval model family initialized from `jhu-clsp/mmBERT` (MIT License) and released under **Apache 2.0**.
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg)](https://pytorch.org/)

## Model Family Lineup
**Riea (`r1`)** is a family of open-weight, CPU-first, multilingual, long-context semantic retrieval models built on modernized bidirectional encoders (`jhu-clsp/mmBERT`). Designed for high-throughput vector search and edge deployment, `riea-r1` pairs **Mid-Layer Adaptive Token Compression** with **Salience-Weighted Pooling**, **Dual-Geometry Distillation**, and **Self-Distilled Matryoshka Quantization-Aware Training**.

| Variant | Status | Backbone | Total / Active Params | Context | MRL Dimensions | Target Use |
---

## 1. Model Family Specification (`riea-r1`)

| Model | Status | Backbone | Total / Active Params | Context | Matryoshka Dims | Target Deployment |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`riea-r1-nano`** | Future | Pruned 6L ModernBERT | 33M / 18M | 2,048 | 384 / 256 / 128 | Browser / Mobile / Ultra-low latency |
| **`riea-r1-small`** | **Active** | `jhu-clsp/mmBERT-small` | 140M / 42M | 8,192 | 384 / 256 / 128 | Colab T4 / Edge / Serverless |
| **`riea-r1-core`** | Planned Flagship | `jhu-clsp/mmBERT-base` | 307M / 110M | 8,192 | 768 / 512 / 256 / 128 | Flagship CPU-first multilingual |
| **`riea-r1-pro`** | Future | `EuroBERT/EuroBERT-610m` | 610M / 470M | 32,768 | 1152 / 768 / 512 / 256 | Server / Enterprise RAG |
| **`riea-r1-nano`** | Future | Pruned 6L ModernBERT | 33M / 18M | 2,048 | `384 / 256 / 128` | Browser / Mobile |
| **`riea-r1-small`** | **Active** | `jhu-clsp/mmBERT-small` | 140M / 42M | 8,192 | `384 / 256 / 128` | **Colab T4 / Edge / Serverless** |
| **`riea-r1-core`** | Planned Flagship | `jhu-clsp/mmBERT-base` | 307M / 110M | 8,192 | `768 / 512 / 256 / 128` | CPU-first Multilingual RAG |
| **`riea-r1-pro`** | Future | `EuroBERT/EuroBERT-610m` | 610M / 470M | 32,768 | `1152 / 768 / 512 / 256` | Server / Enterprise RAG |

## Key Innovations
---

1. **Mid-Layer Adaptive Token Compression (ML-ATC):** Salience-preserving token compression after layer 6 (`0..5` full bidirectional context, `6..21` compressed sequence) with configurable compression ratio $\rho \in [0.33, 1.0]$ and an identity bypass at $\rho = 1.0$.
2. **Dual-Geometry Knowledge Distillation:** Joint embedding-space alignment (`1 - cos + MSE`) and query-document similarity-matrix KL divergence.
3. **Joint Matryoshka & STE Quantization-Aware Training (MRL-STE-QAT):** Nested `{768, 512, 256, 128}` dimensions with decoupled per-vector absmax INT8-STE and 1-bit Binary-STE training.
4. **Positive-Aware Cross-Lingual Hard-Negative Mining (`TopK-PercPos`):** Filters false negatives above $0.95 \cdot s(q, d^+)$ and enforces strict commercial-safe dataset governance (excluding MS MARCO from release weights).
## 2. Architecture & Research Contributions

## Installation
### A. Anchor-Token Residual Routing & Soft-Merge Absorption (`ATRR + SMRA`)
Placed after layer $k = 6$ (following two full global-attention layers in the 22-layer alternating local-global ModernBERT encoder), `ML-ATC` compresses sequences of length $L > L_{\text{th}}$ to $L' = \lceil \rho \cdot L \rceil$ for $\rho \in [0.33, 1.0]$:

1. **Hybrid Salience Scoring (`ATRR`):** Combines a learned MLP scorer with zero-parameter contextual surprise and token norm priors to protect rare entities, identifiers, and code symbols:
   $$s_i = \text{MLP}_{\text{sal}}(h_i) + \lambda_s \frac{\|h_i - \bar{h}_i^{\text{local}}\|_2 + 0.1\|h_i\|_2}{\max_{j \in \mathcal{V}} \left(\|h_j - \bar{h}_j^{\text{local}}\|_2 + 0.1\|h_j\|_2\right)}$$
   where $\bar{h}_i^{\text{local}}$ is masked 3-token local context. Prefix tokens ($i < k_{\text{prefix}}$) are protected; $\mathcal{I} = \text{sort}(\text{TopK}(s, L'))$ preserves original RoPE positions.

2. **Soft-Merge Residual Absorption (`SMRA`):** Retained anchor states $H_{\mathcal{I}}$ absorb semantic context from dropped valid tokens $\mathcal{D} = \mathcal{V} \setminus \mathcal{I}$ via scaled dot-product cross-attention before layers $7\text{--}22$:
   $$H' = H_{\mathcal{I}} + \alpha_{\text{abs}} \cdot \text{softmax}\!\left(\frac{H_{\mathcal{I}} H_{\mathcal{D}}^\top}{\sqrt{d}}\right) W_{\text{abs}} H_{\mathcal{D}}$$
   When $\rho = 1.0$, compression executes a zero-overhead identity bypass.

### B. Multi-Scale Salience-Weighted Pooling (`MS-SWP`)
Instead of uniform mean pooling alone, `SequencePooling(mode="salience_hybrid")` blends masked mean pooling with learned attention-weighted pooling via a learnable gate $g = \sigma(\theta_g)$ initialized near $0.20$:
$$e = (1 - g) \cdot \frac{1}{|\mathcal{V}|}\sum_{i \in \mathcal{V}} h_i + g \cdot \sum_{i \in \mathcal{V}} \text{softmax}_i(w^\top h_i) \, h_i$$

### C. Dual-Geometry Knowledge Distillation
Student representations $E_s \in \mathbb{R}^{d_s}$ are aligned to teacher representations $E_t \in \mathbb{R}^{d_t}$ via a training-only projector $P$ (discarded at inference) and score-matrix KL divergence:
$$\mathcal{L}_{\text{align}} = \frac{1}{B}\sum_{i=1}^B \Big(1 - \cos(\hat{P}(E_{s,i}), E_{t,i})\Big) + \alpha \|\hat{P}(E_{s,i}) - E_{t,i}\|_2^2$$
$$\mathcal{L}_{\text{KL}} = \tau_S^2 \cdot D_{\text{KL}}\!\left(\text{softmax}(S_T / \tau_T) \,\Big\|\, \text{softmax}(S_S / \tau_S)\right)$$

### D. Joint Matryoshka & Self-Distilled Quantization (`MRL-STE-QAT + SDQC`)
For nested dimensions $D$, each slice $v_{:d} = \text{norm}(E_{s,:d})$ is quantized with Straight-Through Estimators using **per-vector absmax INT8 scaling** and **1-bit sign binarization**:
$$\tilde{v}_{:d} = \text{norm}\!\left(s_d \cdot \text{round}_{\text{STE}}\!\left(\text{clip}\!\left(\frac{v_{:d}}{s_d}, -127, 127\right)\right)\right), \quad s_d = \frac{\|v_{:d}\|_\infty}{127} + \epsilon$$
$$\hat{v}_{:d} = \frac{1}{\sqrt{d}} \cdot \text{sign}_{\text{STE}}(v_{:d})$$

To shape the FP32 manifold to be natively quantization-friendly, **Self-Distilled Quantization Consistency (`SDQC`)** minimizes angular drift between each FP32 slice and its quantized counterparts:
$$\mathcal{L}_{\text{MRL-QAT}} = \sum_{d \in D} w_d \Big( \mathcal{L}_{\text{InfoNCE}}(v_{:d}) + \lambda_8 \mathcal{L}_{\text{InfoNCE}}(\tilde{v}_{:d}) + \lambda_1 \mathcal{L}_{\text{InfoNCE}}(\hat{v}_{:d}) + \lambda_c \big[(1 - \cos(v_{:d}, \tilde{v}_{:d})) + \tfrac{1}{2}(1 - \cos(v_{:d}, \hat{v}_{:d}))\big] \Big)$$

---

## 3. Four-Stage Training Curriculum

| Stage | Objective | Primary Loss |
| :--- | :--- | :--- |
| **Stage 1: Alignment** | Align student encoder to teacher space | $\mathcal{L}_{\text{align}}$ |
| **Stage 2: Contrastive** | Retrieval ranking with `TopK-PercPos` hard negatives ($s^- \le 0.95 s^+$) | $\mathcal{L}_{\text{InfoNCE}} + \beta \mathcal{L}_{\text{KL}}$ |
| **Stage 3: Long-Context** | Train `ATRR + SMRA` across $\rho \sim \mathcal{U}[0.33, 1.0]$ | $\mathcal{L}_{\text{InfoNCE}} + \gamma(1 - \cos(e_{\rho}, e_{1.0}))$ |
| **Stage 4: MRL-STE-QAT** | Harden nested dimensions + INT8/Binary quantization | $\mathcal{L}_{\text{MRL-QAT}}$ |

---

## 4. Controlled Local Ablation (`scripts/run_ablation.py`)

Evaluated on a 32-query / 64-doc controlled synthetic retrieval benchmark (`RIAConfig.mini_test()`, CPU):

| Condition | Baseline (`mean`, no MRL/SDQC) | Riea Inventions (`MS-SWP + ATRR/SMRA + SDQC`) | Gain |
| :--- | :--- | :--- | :--- |
| **FP32 @ 64D, $\rho=1.0$** | `NDCG@5 = 1.0000` | `NDCG@5 = 1.0000` | Parity |
| **INT8 @ 32D, $\rho=0.5$** | `NDCG@5 = 0.9185`, `MRR@5 = 0.9010` | **`NDCG@5 = 0.9265`**, **`MRR@5 = 0.9125`** | Zero INT8 drop (`+0.0080`) |
| **Binary @ 32D, $\rho=0.5$** | `NDCG@5 = 0.5637`, `MRR@5 = 0.4896` | **`NDCG@5 = 0.7354`**, **`MRR@5 = 0.6885`** | **`+0.1717` NDCG@5** |

*Full-scale BEIR, MTEB v2, MIRACL, and LoCo evaluations are pending Colab T4 / multi-GPU training runs.*

---

## 5. Quickstart

### Installation
```bash
uv venv .venv
source .venv/bin/activate
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[onnx,dev]"
```

## Quickstart

### Inference API
```python
from ria import RIAEmbedder

model = RIAEmbedder.from_pretrained("YOUR_ORGANIZATION/RIA-Base-307M")
query_vector = model.encode_query("How does semantic retrieval work?")
document_vectors = model.encode_documents([
    "Semantic retrieval uses vector representations.",
    "Neural networks can learn contextual embeddings."
])
scores = model.similarity(query_vector, document_vectors)
model = RIAEmbedder.from_pretrained("YOUR_ORGANIZATION/riea-r1-small")
q_vec = model.encode_query("How does adaptive token compression work?", output_dim=256)
d_vecs = model.encode_documents(
    ["Mid-layer compression retains high-salience entities after layer 6."],
    output_dim=256,
    compression_ratio=0.5,
    precision="int8",
)
scores = model.similarity(q_vec, d_vecs)
```

## Training Pipeline (Stages 1–4)

### Budgeted Colab T4 (16 GB VRAM) Training
```bash
# Run miniature synthetic 4-stage validation locally
python scripts/train.py --stage stage1_alignment --mini-synthetic
python scripts/train.py --stage stage2_contrastive --mini-synthetic
python scripts/train.py --stage stage3_long_context --mini-synthetic
python scripts/train.py --stage stage4_mrl_qat --mini-synthetic
python scripts/run_colab_t4.py \
  --variant small \
  --stage stage2_contrastive \
  --max-samples 50000 \
  --output-dir /content/drive/MyDrive/riea_checkpoints
```

## Evaluation, Benchmarking & Export

### Verification & Benchmarking
```bash
pytest
python scripts/benchmark.py --seq-len 128 --iterations 15
python examples/basic_retrieval.py
```

## Documentation
---

- [Research Audit](research/research_audit.md)
## 6. Research Documentation

- [Research & Blueprint Audit](research/research_audit.md)
- [Architecture Specification](research/architecture.md)
- [Mathematical Formulation](research/mathematical_formulation.md)
- [Dataset & License Governance](research/dataset_analysis.md)
- [Experiment Log](research/experiment_log.md)

---

## 7. License & Citation

This repository is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [LICENSE](LICENSE).

```bibtex
@software{riea2026,
  title  = {Riea: Multilingual Long-Context Semantic Retrieval Models},
  author = {Riea Research Team},
  year   = {2026},
  license = {AGPL-3.0}
}
```
