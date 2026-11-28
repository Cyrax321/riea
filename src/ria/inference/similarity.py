"""Similarity computation across FP32, INT8, and Binary embeddings."""

from __future__ import annotations

import numpy as np
import torch


def cosine_similarity(
    query_vectors: torch.Tensor | np.ndarray,
    document_vectors: torch.Tensor | np.ndarray,
) -> torch.Tensor:
    """Compute pairwise cosine similarity [N_q, N_d] or [N_d] for 1D query."""
    q = torch.as_tensor(query_vectors, dtype=torch.float32)
    d = torch.as_tensor(document_vectors, dtype=torch.float32)
    squeeze_q = q.dim() == 1
    if squeeze_q:
        q = q.unsqueeze(0)
    if d.dim() == 1:
        d = d.unsqueeze(0)

    q_norm = torch.nn.functional.normalize(q, p=2, dim=-1)
    d_norm = torch.nn.functional.normalize(d, p=2, dim=-1)
    scores = torch.matmul(q_norm, d_norm.T)
    return scores.squeeze(0) if squeeze_q else scores


def binary_hamming_similarity(
    query_packed: torch.Tensor | np.ndarray,
    doc_packed: torch.Tensor | np.ndarray,
    dim: int,
) -> torch.Tensor:
    """Compute normalized Hamming similarity in [-1, 1] from uint8 bit-packed vectors."""
    q = np.asarray(query_packed, dtype=np.uint8)
    d = np.asarray(doc_packed, dtype=np.uint8)
    squeeze_q = q.ndim == 1
    if squeeze_q:
        q = q[None, :]
    if d.ndim == 1:
        d = d[None, :]

    xor_bytes = np.bitwise_xor(q[:, None, :], d[None, :, :])
    # Popcount via lookup table
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)
    hamming_dist = lut[xor_bytes].sum(axis=-1)
    sim = 1.0 - 2.0 * (hamming_dist / float(dim))
    out = torch.from_numpy(sim.astype(np.float32))
    return out.squeeze(0) if squeeze_q else out
