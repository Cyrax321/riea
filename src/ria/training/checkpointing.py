"""Checkpointing and resume utilities for RIA training stages."""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch

from ria.models.ria_model import RIAModel


def capture_rng_states() -> dict[str, Any]:
    states: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["cuda"] = torch.cuda.get_rng_state_all()
    return states


def restore_rng_states(states: dict[str, Any] | None) -> None:
    if not states:
        return
    if "python" in states:
        random.setstate(states["python"])
    if "numpy" in states:
        np.random.set_state(states["numpy"])
    if "torch" in states:
        torch.set_rng_state(states["torch"].cpu().to(torch.uint8))
    if "cuda" in states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu().to(torch.uint8) for t in states["cuda"]])


def save_checkpoint(
    checkpoint_dir: str | Path,
    model: RIAModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    stage: str,
    epoch: int,
    global_step: int,
    metrics: dict[str, Any],
    scaler: torch.amp.GradScaler | None = None,
    best_val_loss: float | None = None,
    batch_idx: int = -1,
    save_rng: bool = True,
) -> Path:
    """Save full training state + model weights for resuming or stage handoff."""
    path = Path(checkpoint_dir)
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)

    state = {
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "stage": stage,
        "epoch": epoch,
        "batch_idx": batch_idx,
        "global_step": global_step,
        "best_val_loss": best_val_loss,
        "metrics": metrics,
        "rng_states": capture_rng_states() if save_rng else None,
    }
    torch.save(state, path / "trainer_state.pt")
    (path / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return path


def load_checkpoint(
    checkpoint_dir: str | Path,
    model: RIAModel,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    scaler: torch.amp.GradScaler | None = None,
    map_location: str = "cpu",
    restore_rng: bool = False,
) -> dict[str, Any]:
    """Load model weights and optional optimizer/scheduler/scaler/RNG state."""
    path = Path(checkpoint_dir)
    loaded = RIAModel.from_pretrained(path, init_backbone=False, map_location=map_location)
    model.load_state_dict(loaded.state_dict(), strict=False)

    state_path = path / "trainer_state.pt"
    if state_path.exists():
        state = torch.load(state_path, map_location=map_location, weights_only=False)
        if optimizer is not None and "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None and state.get("scheduler") is not None:
            scheduler.load_state_dict(state["scheduler"])
        if scaler is not None and state.get("scaler") is not None:
            scaler.load_state_dict(state["scaler"])
        if restore_rng and state.get("rng_states") is not None:
            restore_rng_states(state["rng_states"])
        return state
    return {"epoch": 0, "batch_idx": -1, "global_step": 0, "best_val_loss": None, "metrics": {}}
