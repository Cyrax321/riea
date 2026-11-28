"""Dual-geometry knowledge distillation losses."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class EmbeddingAlignmentLoss(nn.Module):
    """Stage 1 & 2 embedding-space alignment: (1 - cos) + alpha * MSE."""

    def __init__(self, mse_weight: float = 1.0) -> None:
        super().__init__()
        self.mse_weight = mse_weight

    def forward(
        self,
        student_projected: torch.Tensor,
        teacher_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        s = F.normalize(student_projected.float(), p=2, dim=-1)
        t = F.normalize(teacher_embeddings.float(), p=2, dim=-1)
        cos_loss = (1.0 - (s * t).sum(dim=-1)).mean()
        mse_loss = F.mse_loss(s, t)
        return cos_loss + self.mse_weight * mse_loss


class ScoreMatrixKLLoss(nn.Module):
    """Stage 2 & 3 query-document similarity-structure KL distillation."""

    def __init__(
        self,
        student_temp: float = 0.05,
        teacher_temp: float = 0.05,
    ) -> None:
        super().__init__()
        self.student_temp = student_temp
        self.teacher_temp = teacher_temp

    def forward(
        self,
        student_scores: torch.Tensor,
        teacher_scores: torch.Tensor,
    ) -> torch.Tensor:
        """KL(softmax(S_T / tau_T) || softmax(S_S / tau_S)) scaled by tau_S^2 in FP32."""
        teacher_probs = F.softmax(teacher_scores.float() / self.teacher_temp, dim=-1)
        student_log_probs = F.log_softmax(student_scores.float() / self.student_temp, dim=-1)
        kl = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")
        return kl * (self.student_temp ** 2)
