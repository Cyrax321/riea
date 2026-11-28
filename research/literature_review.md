# Literature Review

1. **mmBERT: A Modern Multilingual Encoder with Annealed Language Learning** (JHU-CLSP, 2025, arXiv:2509.06888). Introduces 307M-base (110M non-emb) and 140M-small (42M non-emb) ModernBERT encoders trained on 3T tokens across 1,833 languages with 8,192-token context and MIT license.
2. **ModernBERT** (Answer.AI & LightOn, 2024). Introduces alternating local (128-token) and global (every 3 layers) attention, RoPE, GeGLU, and unpadding for fast CPU/GPU bidirectional encoding.
3. **NV-Retriever: Improving text embedding models with effective hard-negative mining** (Moreira et al., 2024, arXiv:2407.15831). Demonstrates `TopK-PercPos` positive-aware filtering ($s(q, d^-) \le 0.95 \cdot s(q, d^+)$) to eliminate false negatives.
4. **Matryoshka Representation Learning (MRL)** (Kusupati et al., NeurIPS 2022, arXiv:2205.13147). Trains nested embedding prefixes $\{768, 512, 256, 128\}$ simultaneously.
5. **Jasper-Token-Compression-600M** (Dun Zhang / Infgrad, 2025). Combines cosine + KL score-matrix distillation with dynamic token compression on a 600M decoder backbone.
6. **EmbeddingGemma-300m** (Google DeepMind, 2025) & **Snowflake-Arctic-Embed-2.0** (Snowflake, 2024). Demonstrate geometric distillation and MRL + QAT in <350M retrievers.
