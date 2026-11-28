"""Tests for Dual-Geometry Distillation losses and projectors."""

import torch

from ria.losses.distillation import EmbeddingAlignmentLoss, ScoreMatrixKLLoss
from ria.modules.dual_geometry import DualGeometryProjector


def test_dual_geometry_losses():
    proj = DualGeometryProjector(student_dim=64, teacher_dim=128)
    s = torch.randn(4, 64, requires_grad=True)
    t = torch.nn.functional.normalize(torch.randn(4, 128), p=2, dim=-1)

    s_proj = proj(s)
    assert s_proj.shape == (4, 128)

    align_loss = EmbeddingAlignmentLoss(mse_weight=1.0)(s_proj, t)
    assert torch.isfinite(align_loss)
    assert align_loss.item() >= 0.0

    student_scores = torch.randn(4, 5, requires_grad=True)
    teacher_scores = torch.randn(4, 5)
    kl_loss = ScoreMatrixKLLoss(student_temp=0.05, teacher_temp=0.05)(
        student_scores, teacher_scores
    )
    assert torch.isfinite(kl_loss)
    (align_loss + kl_loss).backward()
    assert s.grad is not None
    assert student_scores.grad is not None
