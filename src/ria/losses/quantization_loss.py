"""Joint Matryoshka + Quantization-Aware Training (MRL-STE-QAT) loss
with Self-Distilled Quantization Consistency (SDQC) and Bit-Decorrelation.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ria.losses.contrastive import InfoNCELoss
from ria.modules.matryoshka import MatryoshkaHead
from ria.modules.quantization import quantize_binary_ste, quantize_int8_ste


def bit_decorrelation_loss(embeddings: torch.Tensor) -> torch.Tensor:
    """Off-diagonal covariance penalty (VICReg-style) normalized by D*(D-1) in FP32."""
    z = embeddings.float()
    bsz, dim = z.shape
    if bsz <= 1 or dim <= 1:
        return z.new_zeros(())
    z = z - z.mean(dim=0, keepdim=True)
    cov = (z.T @ z) / float(bsz - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    return (off_diag ** 2).sum() / float(dim * (dim - 1))


class MatryoshkaQATLoss(nn.Module):
    """Computes weighted InfoNCE + SDQC + Bit-Decorrelation across MRL dims and precisions."""

    def __init__(
        self,
        dims: Sequence[int] = (768, 512, 256, 128),
        weights: Sequence[float] = (1.0, 0.8, 0.6, 0.4),
        temperature: float = 0.05,
        binary_temperature: float = 0.1,
        int8_weight: float = 0.5,
        binary_weight: float = 0.2,
        consistency_weight: float = 0.25,
        decorr_weight: float = 0.01,
    ) -> None:
        super().__init__()
        self.mrl = MatryoshkaHead(dims=dims, weights=weights)
        self.fp_loss = InfoNCELoss(temperature=temperature)
        self.bin_loss = InfoNCELoss(temperature=binary_temperature)
        self.int8_weight = int8_weight
        self.binary_weight = binary_weight
        self.consistency_weight = consistency_weight
        self.decorr_weight = decorr_weight

    def forward(
        self,
        queries: torch.Tensor,
        positives: torch.Tensor,
        negatives: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        q_fp = queries.float()
        p_fp = positives.float()
        n_fp = negatives.float() if negatives is not None else None

        total = q_fp.new_zeros(())
        metrics: dict[str, float] = {}

        if self.decorr_weight > 0.0:
            l_decorr = 0.5 * (bit_decorrelation_loss(q_fp) + bit_decorrelation_loss(p_fp))
            total = total + self.decorr_weight * l_decorr
            metrics["decorr"] = float(l_decorr.detach().cpu())

        for dim, w in zip(self.mrl.dims, self.mrl.weights):
            q_d = self.mrl.slice_and_normalize(q_fp, dim)
            p_d = self.mrl.slice_and_normalize(p_fp, dim)
            n_d = self.mrl.slice_and_normalize(n_fp, dim) if n_fp is not None else None

            loss_fp = self.fp_loss(q_d, p_d, n_d)
            dim_loss = loss_fp
            metrics[f"fp32_{dim}"] = float(loss_fp.detach().cpu())

            if self.int8_weight > 0.0:
                q_i8 = quantize_int8_ste(q_d)
                p_i8 = quantize_int8_ste(p_d)
                n_i8 = quantize_int8_ste(n_d) if n_d is not None else None
                loss_i8 = self.fp_loss(q_i8, p_i8, n_i8)
                dim_loss = dim_loss + self.int8_weight * loss_i8
                if self.consistency_weight > 0.0:
                    sdqc_i8 = 0.5 * (
                        (1.0 - F.cosine_similarity(q_d.detach(), q_i8, dim=-1)).mean()
                        + (1.0 - F.cosine_similarity(p_d.detach(), p_i8, dim=-1)).mean()
                    )
                    dim_loss = dim_loss + self.consistency_weight * sdqc_i8
                metrics[f"int8_{dim}"] = float(loss_i8.detach().cpu())

            if self.binary_weight > 0.0 and dim % 8 == 0:
                q_bin = quantize_binary_ste(q_d)
                p_bin = quantize_binary_ste(p_d)
                n_bin = quantize_binary_ste(n_d) if n_d is not None else None
                loss_bin = self.bin_loss(q_bin, p_bin, n_bin)
                dim_loss = dim_loss + self.binary_weight * loss_bin
                if self.consistency_weight > 0.0:
                    sdqc_bin = 0.5 * (
                        (1.0 - F.cosine_similarity(q_d.detach(), q_bin, dim=-1)).mean()
                        + (1.0 - F.cosine_similarity(p_d.detach(), p_bin, dim=-1)).mean()
                    )
                    dim_loss = dim_loss + 0.5 * self.consistency_weight * sdqc_bin
                metrics[f"bin_{dim}"] = float(loss_bin.detach().cpu())

            total = total + w * dim_loss

        return total, metrics
