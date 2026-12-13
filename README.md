# Riea (`riea-r1`): Multilingual Long-Context Semantic Retrieval Models

**Riea** is an open-weight, CPU-first, multilingual, long-context semantic retrieval model family initialized from modernized bidirectional encoders (`jhu-clsp/mmBERT`) and released under **GNU AGPL-3.0**.

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg)](https://pytorch.org/)

Designed for high-throughput vector search, hybrid dense-lexical retrieval, and memory-constrained edge deployment, `riea-r1` unifies **Mid-Layer Adaptive Token Compression (`ATRR + SMRA`)**, **Multi-Scale Salience-Weighted Pooling (`MS-SWP`)**, **Sparse Lexical Expansion (`LexicalHead`)**, **Dual-Geometry Knowledge Distillation**, and **Self-Distilled Matryoshka Quantization-Aware Training (`MRL-STE-QAT + SDQC`)**.

---

## 1. Model Family (`riea-r1`)

| Model | Status | Backbone | Total / Non-Emb Params | Context | Matryoshka Dims | Target Deployment |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`riea-r1-nano`** | Future | Pruned 6L ModernBERT | 33M / 18M | 2,048 | `384 / 256 / 128` | Browser / Mobile / Ultra-low latency |
| **`riea-r1-small`** | **Active** | `jhu-clsp/mmBERT-small` | 140M / 42M | 8,192 | `384 / 256 / 128` | Colab T4 / Edge / Serverless |
| **`riea-r1-core`** | Planned Flagship | `jhu-clsp/mmBERT-base` | 307M / 110M | 8,192 | `768 / 512 / 256 / 128` | CPU-first Multilingual RAG |
| **`riea-r1-pro`** | Future | `EuroBERT/EuroBERT-610m` | 610M / 470M | 32,768 | `1152 / 768 / 512 / 256` | Server / Enterprise RAG |

---

## 2. Architecture & Technical Innovations

### 2.1 Mid-Layer Adaptive Token Compression (`ML-ATC`: `ATRR + SMRA`)

Placed after layer $k = 6$ (following two full global-attention layers in the 22-layer alternating local-global `mmBERT` encoder), `ML-ATC` compresses sequences of length $L > L_{\text{th}}$ (`min_length_threshold = 128`) down to $L' = \lceil \rho \cdot L \rceil$ for $\rho \in [0.33, 1.0]$:

1. **Anchor-Token Residual Routing (`ATRR`):** Combines a learned salience MLP with zero-parameter local contextual surprise and token norm priors to protect named entities, technical identifiers, and code symbols:
   $$s_i = \sigma\!\left(\text{MLP}_{\text{sal}}(h_i) + \lambda_s \frac{\|h_i - \bar{h}_i^{\text{local}}\|_2 + 0.1\|h_i\|_2}{\max_{j \in \mathcal{V}} \left(\|h_j - \bar{h}_j^{\text{local}}\|_2 + 0.1\|h_j\|_2\right)}\right)$$
   Prefix tokens ($i < k_{\text{prefix}}$) are protected. Selected anchors $\mathcal{I} = \text{sort}(\text{TopK}(s, L'))$ receive a residual salience gate $\tilde{h}_i = h_i \cdot (1 + \alpha (s_i - 0.5))$ ($\alpha$ initialized to `0.1`) so gradients flow cleanly through `ATRR`.
2. **Block-Local Soft-Merge Residual Absorption (`SMRA`):** Retained anchors $H_{\mathcal{I}}$ absorb semantic context from dropped valid tokens $\mathcal{D} = \mathcal{V} \setminus \mathcal{I}$ using linear-time block-local chunked cross-attention (`smra_block_size = 64`, complexity $O(L \cdot B_d)$) weighted by dropped-token salience bias $\log(s_j + \epsilon)$:
   $$H' = H_{\mathcal{I}} + \alpha_{\text{abs}} \cdot \text{softmax}\!\left(\frac{Q_{\mathcal{I}} K_{\mathcal{D}}^\top}{\sqrt{d}} + \log(s_{\mathcal{D}} + \epsilon)\right) V_{\mathcal{D}}$$
3. **Decoupled RoPE & Sliding-Window Attention:** After layer 6, retained tokens keep their original `position_ids` for Rotary Position Embeddings (`RoPE`), while layers `6..21` compute the 128-token local sliding-window mask over contiguous compressed sequence indices `0..L'-1` so sparse anchors remain connected.
4. **Zero-Overhead Bypass:** When $\rho = 1.0$ or $L \le L_{\text{th}}$, compression executes a pure identity bypass.

### 2.2 Multi-Scale Salience-Weighted Pooling (`MS-SWP`) & Sparse Lexical Head

- **`MS-SWP`:** `SequencePooling(mode="salience_hybrid")` blends masked mean pooling with learned attention-weighted pooling via a learnable gate $g = \sigma(\theta_g)$ initialized near `0.20`:
  $$e = (1 - g) \cdot \frac{1}{|\mathcal{V}|}\sum_{i \in \mathcal{V}} h_i + g \cdot \sum_{i \in \mathcal{V}} \text{softmax}_i(w^\top h_i) \, h_i$$
- **`LexicalHead`:** A lightweight `ReLU(Linear)` token-weight head trained with `LexicalInfoNCELoss` (`0.1` weight) plus `L1` sparsity (`1e-4` weight) on active batch vocabularies, enabling zero-extra-pass hybrid dense+lexical scoring.

### 2.3 Dual-Geometry Knowledge Distillation

Student embeddings $E_s \in \mathbb{R}^{d_s}$ are aligned to offline-cached teacher embeddings $E_t \in \mathbb{R}^{d_t}$ (for example, `Qwen/Qwen3-Embedding-4B` or `0.6B`) using a training-only projection head $P$ (discarded at inference) and similarity-matrix KL divergence:

$$\mathcal{L}_{\text{align}} = \frac{1}{B}\sum_{i=1}^B \Big(1 - \cos(\hat{P}(E_{s,i}), E_{t,i})\Big) + \alpha \|\hat{P}(E_{s,i}) - E_{t,i}\|_2^2$$
$$\mathcal{L}_{\text{KL}} = \tau_S^2 \cdot D_{\text{KL}}\!\left(\text{softmax}(S_T / \tau_T) \,\Big\|\, \text{softmax}(S_S / \tau_S)\right)$$

### 2.4 Joint Matryoshka, Self-Distilled Quantization & Bit Decorrelation (`MRL-STE-QAT + SDQC`)

For each nested Matryoshka dimension $d \in D$, the normalized slice $v_{:d} = \text{norm}(E_{s,:d})$ is trained jointly in FP32, per-vector absmax INT8-STE, and 1-bit Binary-STE:

$$\tilde{v}_{:d} = \text{norm}\!\left(s_d \cdot \text{round}_{\text{STE}}\!\left(\text{clip}\!\left(\frac{v_{:d}}{s_d}, -127, 127\right)\right)\right), \quad s_d = \frac{\|v_{:d}\|_\infty}{127} + \epsilon$$
$$\hat{v}_{:d} = \frac{1}{\sqrt{d}} \cdot \text{sign}_{\text{STE}}(v_{:d})$$

- **Self-Distilled Quantization Consistency (`SDQC`):** Minimizes angular drift between each FP32 slice and its quantized counterparts:
  $$\mathcal{L}_{\text{SDQC}} = \lambda_c \Big[(1 - \cos(v_{:d}, \tilde{v}_{:d})) + \tfrac{1}{2}(1 - \cos(v_{:d}, \hat{v}_{:d}))\Big]$$
- **Bit Decorrelation:** Penalizes off-diagonal feature covariance normalized by $D(D - 1)$ (`decorr_weight = 0.01`) to maximize 1-bit Hamming capacity across dimensions.

---

## 3. Four-Stage Training Curriculum

| Stage | Objective | Primary Loss |
| :--- | :--- | :--- |
| **Stage 1: Alignment** | Align student encoder to teacher geometry | $\mathcal{L}_{\text{align}}$ |
| **Stage 2: Contrastive** | Dense + lexical ranking with `TopK-PercPos` hard negatives ($s^- \le 0.95 s^+$) | $\mathcal{L}_{\text{InfoNCE}} + \beta \mathcal{L}_{\text{KL}} + 0.1\,\mathcal{L}_{\text{lex}}$ |
| **Stage 3: Long-Context** | Asymmetric document compression ($\rho \sim \mathcal{U}[0.33, 1.0]$) | $\mathcal{L}_{\text{InfoNCE}} + \gamma(1 - \cos(e_{\rho}, e_{1.0})) + 0.1\,\mathcal{L}_{\text{lex}}$ |
| **Stage 4: MRL-STE-QAT** | Harden nested dims + INT8/Binary STE + SDQC + Bit Decorrelation | $\mathcal{L}_{\text{MRL-QAT}} + \mathcal{L}_{\text{SDQC}} + 0.01\,\mathcal{L}_{\text{decorr}} + 0.1\,\mathcal{L}_{\text{lex}}$ |

All training pipelines enforce strict commercial-safe license allowlisting (`apache-2.0`, `mit`, `bsd-*`, `cc-by-*`, `cc-by-sa-*`, `cc0-1.0`, `odc-by`, `opus-open`), explicitly excluding MS MARCO / mMARCO and running SHA-256 + `NanoBEIR-en` zero-leakage deduplication.

---

## 4. Verification & Empirical Results

### 4.1 Controlled Component Ablation (`RIAConfig.mini_test`, CPU)

Evaluated on a controlled 32-query / 64-document synthetic retrieval benchmark (`scripts/run_ablation.py`):

| Condition | Baseline (`mean`, no MRL/SDQC) | Riea (`MS-SWP + ATRR/SMRA + SDQC`) | Delta |
| :--- | :--- | :--- | :--- |
| **FP32 @ 64D, $\rho=1.0$** | `NDCG@5 = 1.0000` | `NDCG@5 = 1.0000` | Parity |
| **INT8 @ 32D, $\rho=0.5$** | `NDCG@5 = 0.9185`, `MRR@5 = 0.9010` | **`NDCG@5 = 0.9265`**, **`MRR@5 = 0.9125`** | `+0.0080` NDCG@5 |
| **Binary @ 32D, $\rho=0.5$** | `NDCG@5 = 0.5637`, `MRR@5 = 0.4896` | **`NDCG@5 = 0.7354`**, **`MRR@5 = 0.6885`** | **`+0.1717` NDCG@5** |

### 4.2 `NanoBEIR-en` Baseline Slice (`EXP-001`, 384D FP32)

Evaluated locally on Apple Silicon MPS across `NanoSciFact` and `NanoNFCorpus` (`--max-docs 300`, `scripts/run_nanobeir_sanity.py`) with official model query prompts:

| Model | Query Prefix | NDCG@10 | Recall@10 | MRR@10 |
| :--- | :--- | :---: | :---: | :---: |
| `BAAI/bge-small-en-v1.5` | `"Represent this sentence for searching relevant passages: "` | `0.5817` | `0.6494` | `0.6177` |
| `jhu-clsp/mmBERT-small` (untrained) | `""` | `0.0381` | `0.0768` | `0.0319` |

*Full 13-subset `NanoBEIR-en`, 100K Colab T4 A/B pilot (`EXP-002A`), BEIR, MIRACL, and LoCo evaluations are executed via the turnkey scripts below.*

---

## 5. Quickstart

### Installation

```bash
git clone https://github.com/Cyrax321/riea.git
cd riea
uv venv .venv && source .venv/bin/activate   # macOS/Linux; on Windows: .venv\Scripts\activate
uv pip install -e ".[onnx,dev]"
```

On any machine with Python 3.10+ and PyPI access this works the same way
(CPU is enough; CUDA/MPS are picked up automatically by PyTorch).
No GPU is required to run inference — the model is CPU-first.

### Run the published model (any device, ~2 minutes)

The published checkpoint lives at
[Hugging Face `Cyrax321/riea-r1-small`](https://huggingface.co/Cyrax321/riea-r1-small).
`RIAEmbedder.from_pretrained` loads a **local directory**, so download
the repo files first:

```python
from huggingface_hub import snapshot_download

model_dir = snapshot_download("Cyrax321/riea-r1-small")
print(model_dir)  # local path; ria_config.json + model.safetensors are at the repo root
```

then (note: the snapshot also contains duplicate copies under
`model/` and `checkpoints/best/` — always load from the root via
`model_dir` itself, not those subfolders):

```python
from ria import RIAEmbedder

model = RIAEmbedder.from_pretrained(model_dir, device="cpu")  # "cuda" / "mps" also work

query_vec = model.encode_query(
    "How does adaptive token compression work?",
    output_dim=256,
)
doc_vecs = model.encode_documents(
    [
        "Mid-layer compression retains high-salience entities after layer 6.",
        "Block-local SMRA absorbs dropped-token context in linear time.",
    ],
    output_dim=256,
    compression_ratio=0.5,
    precision="int8",
)
scores = model.similarity(query_vec, doc_vecs)
print(scores)
```

> **Use the Python API above for retrieval.** The standalone ONNX export
> (`onnx/riea-r1-small-fp32.onnx`) only contains the encoder graph — it
> does not include `MS-SWP` pooling, the projection head, or Matryoshka
> slicing. Independent BEIR evaluation of the bare ONNX export with
> mean-pooling scored far below the published numbers (SciFact
> nDCG@10 0.094, NFCorpus nDCG@10 0.071, full-corpus retrieval), which
> is expected because the pooling/projection stages are missing from
> that graph. The full `RIAEmbedder` path above is the supported way
> to reproduce the NanoBEIR results in Section 4.

### Colab T4 (16 GB VRAM) A/B Pilot & Verification

```bash
# Run unit & gradient test suite
pytest

# Build 100K commercial-safe zero-leakage pilot dataset
python scripts/prepare_pilot_data.py --limit 100000 --output-dir artifacts/pilot_100k

# Benchmark offline teacher throughput on T4 (Qwen3-4B NF4 vs Qwen3-0.6B FP16)
python scripts/cache_teacher_embeddings.py --benchmark-teacher

# Arm A (Control): Vanilla mmBERT-small (3 epochs Stage 2, compute-matched)
python scripts/run_colab_t4.py --mode vanilla --variant small --stage all_pilot \
  --data-dir artifacts/pilot_100k --max-samples 100000 --eval-nanobeir \
  --output-dir /content/drive/MyDrive/riea_pilot

# Arm B (Treatment): Full riea-r1-small (Stage 2 -> 3 -> 4, 1 epoch each)
python scripts/run_colab_t4.py --mode riea --variant small --stage all_pilot \
  --data-dir artifacts/pilot_100k --max-samples 100000 --eval-nanobeir \
  --output-dir /content/drive/MyDrive/riea_pilot
```

---

## 6. Research Documentation

- [Research & Blueprint Audit](research/research_audit.md)
- [Architecture Specification](research/architecture.md)
- [Mathematical Formulation](research/mathematical_formulation.md)
- [Dataset & License Governance](research/dataset_analysis.md)
- [Experiment Log](research/experiment_log.md)

---

## 7. License & Citation

This repository is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**. See [LICENSE](LICENSE) for full terms.

```bibtex
@software{riea2026,
  title   = {Riea: Multilingual Long-Context Semantic Retrieval Models},
  author  = {Riea Research Team},
  year    = {2026},
  license = {AGPL-3.0}
}
```
