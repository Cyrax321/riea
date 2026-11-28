"""Dual-Geometry Knowledge Distillation projection module."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DualGeometryProjector(nn.Module):
    """Projects student embeddings into teacher dimension for geometric alignment.

    Used only during training (Stage 1 & Stage 2); discarded at inference time.
    """

    def __init__(self, student_dim: int, teacher_dim: int) -> None:
        super().__init__()
        self.student_dim = student_dim
        self.teacher_dim = teacher_dim
        if student_dim == teacher_dim:
            self.proj: nn.Module = nn.Identity()
        else:
            self.proj = nn.Sequential(
                nn.Linear(student_dim, teacher_dim),
                nn.LayerNorm(teacher_dim),
            )

    def forward(self, student_embeddings: torch.Tensor) -> torch.Tensor:
        projected = self.proj(student_embeddings)
        return F.normalize(projected, p=2, dim=-1)
