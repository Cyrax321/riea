# RIA Research & Architecture Audit

**Document Status:** Verified Independent Audit  
**Target Project:** Retrieval Intelligence Agent (RIA) — `RIA-Base-307M` & `RIA-Tiny-140M`  
**Primary Backbone:** `jhu-clsp/mmBERT-base`

---

## 1. Executive Summary of Audit Findings

We independently audited every model, paper, dataset, license, architectural assumption, and performance target in the supplied RIA research blueprint. **The core direction (mmBERT-base + dual-geometry distillation + mid-layer token compression + MRL/QAT) is technically sound and commercially viable under Apache 2.0**, provided five critical corrections are made before implementation:

1. **RAM Target Contradiction (`<250 MB` vs. `<400 MB`):** The objective states `<250 MB RAM (INT8)`, whereas Section 7 specifies `<400 MB` RSS (`315 MB` INT8 ONNX, `210 MB` INT4-emb + INT8-attn). With a 256,000-token vocabulary (`196.6M` embedding parameters), INT8 weights alone occupy ~307 MB. `<250 MB` total process RSS is **not achievable with INT8 embeddings on `RIA-Base-307M`**; it requires either INT4 embedding-table quantization (`~210 MB` weights) or `RIA-Tiny-140M`.
2. **ML-ATC Pooling Mechanism (`AdaptiveAvgPool1d` Flaw):** Blind `AdaptiveAvgPool1d` blurs adjacent tokens (destroying rare entities, identifiers, and code symbols) and creates dynamic-shape ONNX export issues. We replace it with **Salience-Preserving Adaptive Token Compression** (learned MLP importance scoring + top-$k$ / soft-merge retention + explicit $\rho=1.0$ identity bypass) with updated `attention_mask` and `position_ids` for layers 7–22.
3. **INT8 STE Quantization Scaling Bug:** The blueprint formula $\text{round}(\text{clip}(v_{:d}, -1, 1) \cdot 127) / 127$ fails on L2-normalized 768D vectors whose coordinates are typically $\sim 1/\sqrt{768} \approx 0.036$, wasting 95% of the INT8 dynamic range. We correct this to **per-vector absmax scaling**: $s = \max(|v_{:d}|)/127$, $\tilde{v}_{:d} = s \cdot \text{round}(\text{clip}(v_{:d}/s, -127, 127))$.
4. **Binary vs. INT8 Optimization Asymmetry:** Sign-based binary quantization (`sign(v)`) has discontinuous gradients at 0 and norm $\sqrt{d}$ vs. $1$ for unit vectors. Binary and INT8 QAT must be decoupled with independent loss weights and temperature scaling, and evaluated separately.
5. **Dataset License Hygiene:** `msmarco`, `msmarco-hard-negatives`, and `mmarco` carry Microsoft Research non-commercial terms. `embedding-training-data` and `bge-m3-data` have mixed per-subset licenses. Commercial Apache 2.0 training must enforce a strict allowlist filter.

---

## 2. Verification of Models & Licenses (Hugging Face API)

All 17 referenced models were queried via the Hugging Face Hub API and verified as existing:

| Model ID | Exists | Verified License | Notes |
| :--- | :---: | :--- | :--- |
| `jhu-clsp/mmBERT-base` | Yes | MIT | Primary backbone |
| `jhu-clsp/mmBERT-small` | Yes | MIT | Lightweight sibling (`RIA-Tiny-140M`) |
| `microsoft/harrier-oss-v1-270m` | Yes | MIT | Causal decoder baseline |
| `microsoft/harrier-oss-v1-27b` | Yes | MIT | Optional large teacher |
| `google/embeddinggemma-300m` | Yes | Gemma License | Non-Apache/MIT, 2K ctx |
| `jinaai/jina-embeddings-v5-text-nano` | Yes | CC BY-NC 4.0 | Non-commercial |
| `Snowflake/snowflake-arctic-embed-m-v2.0` | Yes | Apache 2.0 | 8K ctx, requires `trust_remote_code` |
| `Alibaba-NLP/gte-modernbert-base` | Yes | Apache 2.0 | English-only, 8K ctx |
| `nomic-ai/nomic-embed-text-v2-moe` | Yes | Apache 2.0 | 475M total / 305M active, 512 ctx |
| `infgrad/Jasper-Token-Compression-600M` | Yes | MIT | Bilingual EN/ZH, 600M |
| `Qwen/Qwen3-Embedding-0.6B` | Yes | Apache 2.0 | Decoder baseline |
| `Qwen/Qwen3-Embedding-4B` | Yes | Apache 2.0 | Primary teacher (permissive) |
| `BAAI/bge-m3` | Yes | MIT | 568M XLM-R |
| `BAAI/bge-small-en-v1.5` | Yes | MIT | 33M EN baseline |
| `intfloat/multilingual-e5-small` | Yes | MIT | 118M MiniLM |
| `EuroBERT/EuroBERT-210m` | Yes | Apache 2.0 | Alternative backbone |
| `answerdotai/ModernBERT-base` | Yes | Apache 2.0 | EN+Code alternative |

---

## 3. Verification of `mmBERT` Backbone Specifications

Inspected directly from `config.json` and `tokenizer_config.json` on Hugging Face:

| Parameter | Blueprint Claim | Verified Value (`mmBERT-base`) | Verified Value (`mmBERT-small`) | Status |
| :--- | :--- | :--- | :--- | :--- |
| `model_type` | ModernBERT | `modernbert` (`ModernBertForMaskedLM`) | `modernbert` (`ModernBertForMaskedLM`) | Verified |
| `hidden_size` | 768 | `768` | `384` | Verified |
| `num_hidden_layers` | 22 | `22` | `22` | Verified |
| `num_attention_heads` | — | `12` | `6` | Verified |
| `intermediate_size` | — | `1152` (GeGLU) | `1152` (GeGLU) | Verified |
| `vocab_size` | 256K | `256000` (Gemma 2 tokenizer) | `256000` | Verified |
| `max_position_embeddings` | 8,192 | `8192` | `8192` | Verified |
| `local_attention` | Alternating local-global | `128` (window), global every `3` layers | `128`, global every `3` layers | Verified |
| `global_rope_theta` / `local_rope_theta` | RoPE | `160000` / `160000` | `160000` / `160000` | Verified |
| Embedding Params | ~197M | `256,000 × 768 = 196,608,000` (~196.6M) | `256,000 × 384 = 98,304,000` (~98.3M) | Verified |
| Non-Embedding Params | 110M | ~110.4M | ~41.7M | Verified |
| Tokenizer | Fast, 8K | `PreTrainedTokenizerFast`, `model_max_length=8192` | `PreTrainedTokenizerFast`, `model_max_length=8192` | Verified |

**Key Architectural Implication:** Because `global_attn_every_n_layers = 3`, layers `0, 3, 6, 9, 12, 15, 18, 21` (0-indexed) use full global attention. Placing ML-ATC **after layer index 5 (the 6th layer)** or **after layer index 6 (the 7th layer)** ensures at least two global attention layers (`0, 3`, or `0, 3, 6`) have contextualized the full sequence before compression. We default to compression after the first 6 layers (`layer_idx=6`, i.e., layers `0..5` run full sequence, or configurable `compression_layer=6` after layer 6).

---

## 4. Verification of Datasets & Papers

### Datasets (Hugging Face Hub API)
All 8 cataloged datasets exist on Hugging Face:
- `sentence-transformers/embedding-training-data` (mixed per-file licenses — requires allowlist)
- `Shitao/bge-m3-data` (mixed open research — audit required before commercial release)
- `sentence-transformers/msmarco` & `msmarco-hard-negatives` (non-commercial — academic ablation only)
- `unicamp-dl/mmarco` (inherits MS MARCO non-commercial restriction)
- `sentence-transformers/quantized-retrieval-data` (Apache 2.0 / source-inherited)
- `sentence-transformers/parallel-sentences-opus-100` (OPUS open terms)
- `sentence-transformers/NanoBEIR-en` (Apache 2.0 / BEIR validation proxy)

### Core Research Papers Verified
- **mmBERT:** *mmBERT: A Modern Multilingual Encoder with Annealed Language Learning* (JHU-CLSP, arXiv:2509.06888).
- **NV-Retriever (`TopK-PercPos`):** Moreira et al. (2024), *NV-Retriever: Improving text embedding models with effective hard-negative mining* (arXiv:2407.15831).
- **MRL:** Kusupati et al. (2022), *Matryoshka Representation Learning* (NeurIPS 2022).
- **Jasper-Token-Compression-600M:** Dun Zhang / Infgrad (Nov 2025), dynamic token compression + cosine/KL distillation.

---

## 5. Corrected Technical Targets

- **Weights & License:** Apache 2.0 (fully compatible with `mmBERT-base` MIT license and `Qwen3-Embedding-4B` Apache 2.0 teacher).
- **Realistic Memory Targets (`RIA-Base-307M`):**
  - FP16/BF16: ~614 MB weights
  - ONNX Dynamic INT8: ~310 MB weights, `<400 MB` RSS for typical 512-token queries
  - ONNX INT4-Embedding + INT8-Body: ~210 MB weights, `<280 MB` RSS
- **Unverified Claims Flagged:** Published benchmark numbers in Section 2 and Section 8 are author-reported until independently reproduced in `EXP-001` under unified hardware. Local development hardware (Apple Silicon ARM64, 8 GB RAM) supports full unit tests, ONNX export/parity, CPU latency/RAM benchmarking, and miniature synthetic 4-stage training validation; full 15M-example training requires multi-GPU H100/A100 compute.
