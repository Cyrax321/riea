"""Learning rate schedulers for RIA training stages."""

from __future__ import annotations

import math

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def build_scheduler(
    optimizer: Optimizer,
    num_training_steps: int,
    warmup_ratio: float = 0.05,
    scheduler_type: str = "cosine",
) -> LambdaLR:
    """Build warmup + cosine or linear decay LR scheduler."""
    warmup_steps = max(1, int(num_training_steps * warmup_ratio)) if num_training_steps > 1 else 0

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(
            max(1, num_training_steps - warmup_steps)
        )
        progress = min(1.0, max(0.0, progress))
        if scheduler_type == "linear":
            return max(0.0, 1.0 - progress)
        # Cosine decay
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)
