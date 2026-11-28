"""Checkpointing and resume utilities for RIA training stages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from ria.models.ria_model import RIAModel


def save_checkpoint(
    checkpoint_dir: str | Path,
    model: RIAModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    stage: str,
    epoch: int,
    global_step: int,
    metrics: dict[str, Any],
) -> Path:
    """Save full training state + model weights for resuming or stage handoff."""
    path = Path(checkpoint_dir)
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)

    state = {
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "stage": stage,
        "epoch": epoch,
        "global_step": global_step,
        "metrics": metrics,
    }
    torch.save(state, path / "trainer_state.pt")
    (path / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return path


def load_checkpoint(
    checkpoint_dir: str | Path,
    model: RIAModel,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    map_location: str = "cpu",
) -> dict[str, Any]:
    """Load model weights and optional optimizer/scheduler state."""
    path = Path(checkpoint_dir)
    loaded = RIAModel.from_pretrained(path, init_backbone=False, map_location=map_location)
    model.load_state_dict(loaded.state_dict(), strict=False)

    state_path = path / "trainer_state.pt"
    if state_path.exists():
        state = torch.load(state_path, map_location=map_location, weights_only=True)
        if optimizer is not None and "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None and state.get("scheduler") is not None:
            scheduler.load_state_dict(state["scheduler"])
        return state
    return {"epoch": 0, "global_step": 0, "metrics": {}}
