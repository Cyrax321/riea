# Mathematical Formulation

## 1. Mid-Layer Adaptive Token Compression (ML-ATC)

Given layer-$k$ hidden states $H^{(k)} \in \mathbb{R}^{B \times L \times d}$ and attention mask $M \in \{0, 1\}^{B \times L}$, for $\rho \in (0, 1)$ and $L > L_{\text{th}}$:

$$s = \text{MLP}_{\text{sal}}(H^{(k)}) \in \mathbb{R}^{B \times L}, \quad \tilde{s}_i = \begin{cases} +\infty & i < k_{\text{prefix}} \land M_i = 1 \\ s_i & M_i = 1 \\ -\infty & M_i = 0 \end{cases}$$

Target compressed length per batch: $L' = \max(k_{\text{prefix}}, \lceil \rho \cdot L \rceil)$. Let $\mathcal{I} = \text{sort}(\text{TopK}(\tilde{s}, L'))$ be the ordered indices of retained tokens. To avoid losing surrounding context of dropped tokens, we form a residual local blend before gathering:

$$\tilde{H}^{(k)} = H^{(k)} + \gamma \cdot \text{AvgPool1d}_{k=3}(H^{(k)}), \quad H' = \text{Gather}(\tilde{H}^{(k)}, \mathcal{I}), \quad P' = \mathcal{I}$$

where $P'$ preserves the original RoPE positions of retained tokens.

## 2. Dual-Geometry Knowledge Distillation

Let $E_s \in \mathbb{R}^{B \times d_s}$ be the L2-normalized student embedding, $E_t \in \mathbb{R}^{B \times d_t}$ be the L2-normalized teacher embedding, and $P: \mathbb{R}^{d_s} \to \mathbb{R}^{d_t}$ be the alignment projection.

**Embedding-Space Alignment (Stage 1 & 2):**
$$\mathcal{L}_{\text{emb}} = \frac{1}{B}\sum_{i=1}^B \left(1 - \cos(\text{norm}(P(E_{s,i})), E_{t,i})\right) + \alpha \cdot \|\text{norm}(P(E_{s,i})) - E_{t,i}\|_2^2$$

**Query-Document Similarity-Structure Alignment (Stage 2 & 3):**
Given teacher similarity matrix $S_T \in \mathbb{R}^{B \times (1 + N_{\text{neg}})}$ and student similarity matrix $S_S \in \mathbb{R}^{B \times (1 + N_{\text{neg}})}$:
$$\mathcal{L}_{\text{KL}} = \tau_S^2 \cdot \text{KL}\left(\text{softmax}(S_T / \tau_T) \,\|\, \text{softmax}(S_S / \tau_S)\right)$$

## 3. Contrastive Retrieval Objective (InfoNCE)

With query $q_i$, positive $d_i^+$, and hard negatives $\{d_{i,j}^-\}_{j=1}^K$ plus in-batch negatives:
$$\mathcal{L}_{\text{InfoNCE}} = -\log \frac{\exp(\cos(q_i, d_i^+) / \tau)}{\exp(\cos(q_i, d_i^+) / \tau) + \sum_j \exp(\cos(q_i, d_{i,j}^-) / \tau)}$$

## 4. Joint Matryoshka & STE Quantization-Aware Training (MRL-STE-QAT)

For nested dimensions $D = \{768, 512, 256, 128\}$ with weights $w_d$:
- **FP32 slice:** $v_{:d} = \text{norm}(E_{s, :d})$
- **INT8 STE slice:** $s_d = \max(|v_{:d}|) / 127 + \epsilon$, $\tilde{v}_{:d} = \text{norm}\left(s_d \cdot \text{STE\_round}(\text{clip}(v_{:d} / s_d, -127, 127))\right)$
- **Binary STE slice:** $\hat{v}_{:d} = \frac{1}{\sqrt{d}} \cdot \text{STE\_sign}(v_{:d})$

$$\mathcal{L}_{\text{MRL-QAT}} = \sum_{d \in D} w_d \left(\mathcal{L}_{\text{ret}}(v_{:d}) + \lambda_{\text{int8}}\mathcal{L}_{\text{ret}}(\tilde{v}_{:d}) + \lambda_{\text{bin}}\mathcal{L}_{\text{ret}}(\hat{v}_{:d})\right)$$
