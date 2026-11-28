# RIA Architecture Specification

## Overview

**RIA-Base-307M** is a bidirectional semantic retrieval model initialized from `jhu-clsp/mmBERT-base` (307M total parameters: 196.6M vocabulary embedding parameters + 110.4M non-embedding transformer parameters; 22 layers, hidden size 768, 12 heads, GeGLU MLP intermediate size 1152, alternating 128-token local and global attention every 3 layers, RoPE up to 8,192 tokens).

**RIA-Tiny-140M** is its lightweight sibling initialized from `jhu-clsp/mmBERT-small` (140M total / 41.7M non-embedding parameters, hidden size 384, 6 heads).

## Architectural Components

1. **Multilingual Bidirectional Encoder (`ria.models.encoder.RIAEncoder`)**
   - Wraps `ModernBertModel` (or a configurable `ModernBertConfig` for unit testing / custom scales).
   - Splits the 22-layer encoder into **early layers** (`0..compression_layer-1`, default `0..5`) and **late layers** (`compression_layer..21`, default `6..21`).
   - Preserves full bidirectional attention, RoPE positional encodings, and Gemma-2 256K tokenizer compatibility.

2. **Mid-Layer Adaptive Token Compression (`ria.modules.adaptive_compression.MidLayerAdaptiveTokenCompression`)**
   - Placed after layer 6 (`compression_layer=6`), where two global attention layers (`0` and `3`) have already contextualized rare entities, identifiers, and code symbols.
   - **No-Compression Path:** When `compression_ratio >= 1.0` or sequence length `<= min_length_threshold` (128), executes a zero-overhead identity bypass.
   - **Salience-Preserving Compression:**
     - Computes per-token salience logits $s_i = \text{MLP}(h_i)$ masked by valid `attention_mask`.
     - Always preserves the first $k_{\text{prefix}}$ tokens (e.g., `[CLS]`/`[BOS]`) and selects the highest-salience tokens to reach target length $L' = \max(k_{\text{min}}, \lceil \rho \cdot L_{\text{valid}} \rceil)$, sorting selected indices in original sequence order to preserve RoPE relative ordering.
     - Applies a residual local context gather (weighted blend with neighbor mean) so dropped tokens still contribute local context without blurring high-salience entity tokens.
     - Produces updated `hidden_states`, `attention_mask`, and `position_ids` for layers `6..21`.

3. **Pooling & Matryoshka Projection (`ria.models.pooling`, `ria.models.projection`, `ria.modules.matryoshka`)**
   - Masked mean pooling (with optional CLS/last-token modes).
   - Linear + LayerNorm + residual projection head supporting nested Matryoshka dimensions $D \in \{768, 512, 256, 128\}$ (or $\{384, 256, 128\}$ for Tiny), each L2-normalized independently.

4. **Dual-Geometry Teacher Projection (`ria.modules.dual_geometry`)**
   - Training-only linear/MLP projection mapping student embeddings ($d_s = 768$) to teacher space ($d_t = 2560$ for `Qwen3-Embedding-4B`) for cosine + MSE alignment, discarded at inference time.

5. **Quantization-Aware Training (`ria.modules.quantization`)**
   - **INT8 STE:** Per-vector absmax scaling $s = \max(|v|)/127$, $\tilde{v} = s \cdot \text{round}(\text{clip}(v/s, -127, 127))$ with straight-through gradients.
   - **Binary STE:** $\hat{v} = \text{sign}(v)$ (with $\text{sign}(0) = +1$) and bounded STE gradient on $[-1, 1]$ (`hardtanh` backward), normalized by $1/\sqrt{d}$ for cosine-compatible similarity.
