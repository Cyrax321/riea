"""Four-stage training pipeline for Retrieval Intelligence Agent (RIA)."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import random
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ria.losses.contrastive import InfoNCELoss, LexicalInfoNCELoss
from ria.losses.distillation import EmbeddingAlignmentLoss, ScoreMatrixKLLoss
from ria.losses.quantization_loss import MatryoshkaQATLoss
from ria.models.ria_model import RIAModel
from ria.training.checkpointing import load_checkpoint, save_checkpoint
from ria.training.optimizer import build_optimizer
from ria.training.scheduler import build_scheduler

logger = logging.getLogger(__name__)


@dataclass
class StageConfig:
    stage: str = "stage2_contrastive"
    epochs: int = 1
    lr: float = 3e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    scheduler_type: str = "cosine"
    grad_clip_norm: float = 1.0
    grad_accum_steps: int = 1
    use_amp_fp16: bool = False
    gradient_checkpointing: bool = False
    infonce_temperature: float = 0.05
    mse_weight: float = 1.0
    kl_weight: float = 1.0
    kl_student_temp: float = 0.05
    kl_teacher_temp: float = 0.05
    compression_ratio_min: float = 0.33
    compression_ratio_max: float = 1.0
    identity_preservation_weight: float = 0.25
    int8_weight: float = 0.5
    binary_weight: float = 0.2
    binary_temperature: float = 0.1
    decorr_weight: float = 0.01
    lexical_infonce_weight: float = 0.1
    lexical_sparsity_weight: float = 1.0e-4
    decorr_weight: float = 0.01
    lexical_infonce_weight: float = 0.1
    lexical_sparsity_weight: float = 1.0e-4


class RIATrainer:
    """Executes Stage 1-4 training, validation, and checkpointing."""

    def __init__(
        self,
        model: RIAModel,
        stage_config: StageConfig,
        output_dir: str | Path,
        device: str | torch.device | None = None,
    ) -> None:
        self.model = model
        self.cfg = stage_config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model.to(self.device)
        if self.cfg.gradient_checkpointing and hasattr(self.model.encoder, "enable_gradient_checkpointing"):
            self.model.encoder.enable_gradient_checkpointing()
        self.use_fp16 = bool(self.cfg.use_amp_fp16 and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_fp16)

        self.align_loss = EmbeddingAlignmentLoss(mse_weight=self.cfg.mse_weight)
        self.infonce_loss = InfoNCELoss(temperature=self.cfg.infonce_temperature)
        self.lexical_infonce_loss = LexicalInfoNCELoss(temperature=0.2)
        self.kl_loss = ScoreMatrixKLLoss(
            student_temp=self.cfg.kl_student_temp,
            teacher_temp=self.cfg.kl_teacher_temp,
        )
        self.mrl_qat_loss = MatryoshkaQATLoss(
            dims=self.model.config.matryoshka_dims,
            weights=self.model.config.matryoshka_weights,
            temperature=self.cfg.infonce_temperature,
            binary_temperature=self.cfg.binary_temperature,
            int8_weight=self.cfg.int8_weight,
            binary_weight=self.cfg.binary_weight,
            decorr_weight=self.cfg.decorr_weight,
        )
        self._rng = random.Random(42)

    def _move_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        moved: dict[str, Any] = {}
        for k, v in batch.items():
            moved[k] = v.to(self.device) if isinstance(v, torch.Tensor) else v
        return moved

    def _encode_negatives(
        self,
        batch: dict[str, Any],
        compression_ratio: float = 1.0,
    ) -> torch.Tensor | None:
        if "neg_input_ids" not in batch:
            return None
        bsz = batch["query_input_ids"].size(0)
        num_negs = batch["num_negatives"]
        neg_out = self.model(
            input_ids=batch["neg_input_ids"],
            attention_mask=batch["neg_attention_mask"],
            compression_ratio=compression_ratio,
        )
        return neg_out["base_embeddings"].view(bsz, num_negs, -1)

    def compute_stage_loss(self, batch: dict[str, Any]) -> tuple[torch.Tensor, dict[str, float]]:
        stage = self.cfg.stage

        if stage == "stage1_alignment":
            q_out = self.model(
                batch["query_input_ids"],
                batch["query_attention_mask"],
                compression_ratio=1.0,
                return_teacher_proj=True,
            )
            p_out = self.model(
                batch["pos_input_ids"],
                batch["pos_attention_mask"],
                compression_ratio=1.0,
                return_teacher_proj=True,
            )
            if "teacher_projected" in q_out and "teacher_query_emb" in batch:
                loss_q = self.align_loss(q_out["teacher_projected"], batch["teacher_query_emb"])
                loss_p = self.align_loss(p_out["teacher_projected"], batch["teacher_pos_emb"])
                loss = 0.5 * (loss_q + loss_p)
            else:
                loss = self.infonce_loss(q_out["embeddings"], p_out["embeddings"])
            return loss, {"loss": float(loss.detach().cpu())}

        if stage == "stage2_contrastive":
            use_lex = self.model.config.use_lexical_head and self.cfg.lexical_sparsity_weight > 0.0
            q_out = self.model(
                batch["query_input_ids"],
                batch["query_attention_mask"],
                compression_ratio=1.0,
                return_teacher_proj=True,
                return_lexical=use_lex,
            )
            p_out = self.model(
                batch["pos_input_ids"],
                batch["pos_attention_mask"],
                compression_ratio=1.0,
                return_teacher_proj=True,
                return_lexical=use_lex,
            )
            n_emb = self._encode_negatives(batch, compression_ratio=1.0)
            loss = self.infonce_loss(q_out["embeddings"], p_out["embeddings"], n_emb)

            if use_lex and "lexical_l1_loss" in q_out:
                lex_l1 = 0.5 * (q_out["lexical_l1_loss"] + p_out["lexical_l1_loss"])
                lex_nce = self.lexical_infonce_loss(
                    batch["query_input_ids"],
                    q_out["lexical_token_weights"],
                    batch["pos_input_ids"],
                    p_out["lexical_token_weights"],
                )
                loss = (
                    loss
                    + self.cfg.lexical_infonce_weight * lex_nce
                    + self.cfg.lexical_sparsity_weight * lex_l1
                )

            if "teacher_scores" in batch and n_emb is not None:
                docs = torch.cat([p_out["embeddings"].unsqueeze(1), n_emb], dim=1)
                student_scores = torch.bmm(
                    q_out["embeddings"].float().unsqueeze(1), docs.float().transpose(1, 2)
                ).squeeze(1)
                loss = loss + self.cfg.kl_weight * self.kl_loss(
                    student_scores, batch["teacher_scores"]
                )
            return loss, {"loss": float(loss.detach().cpu())}

        if stage == "stage3_long_context":
            # Asymmetric compression: queries stay at rho=1.0; documents use rho ~ U(0.33, 1.0)
            rho = self._rng.uniform(
                self.cfg.compression_ratio_min, self.cfg.compression_ratio_max
            )
            use_lex = self.model.config.use_lexical_head and self.cfg.lexical_sparsity_weight > 0.0
            q_full = self.model(
                batch["query_input_ids"],
                batch["query_attention_mask"],
                compression_ratio=1.0,
                return_lexical=use_lex,
            )
            p_full = self.model(
                batch["pos_input_ids"], batch["pos_attention_mask"], compression_ratio=1.0
            )
            p_comp = self.model(
                batch["pos_input_ids"],
                batch["pos_attention_mask"],
                compression_ratio=rho,
                return_lexical=use_lex,
            )
            n_emb = self._encode_negatives(batch, compression_ratio=rho)
            loss_ret = self.infonce_loss(q_full["embeddings"], p_comp["embeddings"], n_emb)
            loss_id = (
                1.0
                - F.cosine_similarity(
                    p_comp["embeddings"].float(), p_full["embeddings"].detach().float(), dim=-1
                )
            ).mean()
            loss = loss_ret + self.cfg.identity_preservation_weight * loss_id
            if use_lex and "lexical_l1_loss" in q_full:
                lex_l1 = 0.5 * (q_full["lexical_l1_loss"] + p_comp["lexical_l1_loss"])
                lex_nce = self.lexical_infonce_loss(
                    batch["query_input_ids"],
                    q_full["lexical_token_weights"],
                    batch["pos_input_ids"],
                    p_comp["lexical_token_weights"],
                )
                loss = (
                    loss
                    + self.cfg.lexical_infonce_weight * lex_nce
                    + self.cfg.lexical_sparsity_weight * lex_l1
                )
            return loss, {"loss": float(loss.detach().cpu()), "rho": rho}

        if stage == "stage4_mrl_qat":
            use_lex = self.model.config.use_lexical_head and self.cfg.lexical_sparsity_weight > 0.0
            q_out = self.model(
                batch["query_input_ids"],
                batch["query_attention_mask"],
                compression_ratio=1.0,
                return_lexical=use_lex,
            )
            p_out = self.model(
                batch["pos_input_ids"],
                batch["pos_attention_mask"],
                compression_ratio=1.0,
                return_lexical=use_lex,
            )
            n_emb = self._encode_negatives(batch, compression_ratio=1.0)
            loss, metrics = self.mrl_qat_loss(q_out["base_embeddings"], p_out["base_embeddings"], n_emb)
            if use_lex and "lexical_l1_loss" in q_out:
                lex_l1 = 0.5 * (q_out["lexical_l1_loss"] + p_out["lexical_l1_loss"])
                lex_nce = self.lexical_infonce_loss(
                    batch["query_input_ids"],
                    q_out["lexical_token_weights"],
                    batch["pos_input_ids"],
                    p_out["lexical_token_weights"],
                )
                loss = (
                    loss
                    + self.cfg.lexical_infonce_weight * lex_nce
                    + self.cfg.lexical_sparsity_weight * lex_l1
                )
                metrics["lex_l1"] = float(lex_l1.detach().cpu())
            metrics["loss"] = float(loss.detach().cpu())
            return loss, metrics

        raise ValueError(f"Unknown training stage: {stage}")

    @torch.no_grad()
    def evaluate(self, val_loader: DataLoader) -> dict[str, float]:
        self.model.eval()
        losses: list[float] = []
        for batch in val_loader:
            batch = self._move_batch(batch)
            loss, _ = self.compute_stage_loss(batch)
            losses.append(float(loss.detach().cpu()))
        self.model.train()
        return {"val_loss": sum(losses) / max(1, len(losses))}

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        resume_from: str | Path | None = None,
    ) -> dict[str, Any]:
        total_steps = max(
            1, (len(train_loader) // max(1, self.cfg.grad_accum_steps)) * self.cfg.epochs
        )
        optimizer = build_optimizer(
            self.model, lr=self.cfg.lr, weight_decay=self.cfg.weight_decay
        )
        scheduler = build_scheduler(
            optimizer,
            num_training_steps=total_steps,
            warmup_ratio=self.cfg.warmup_ratio,
            scheduler_type=self.cfg.scheduler_type,
        )

        start_epoch = 0
        global_step = 0
        if resume_from is not None:
            state = load_checkpoint(
                resume_from, self.model, map_location=str(self.device)
            )
            if state.get("stage") == self.cfg.stage:
                load_checkpoint(
                    resume_from,
                    self.model,
                    optimizer,
                    scheduler,
                    map_location=str(self.device),
                )
                start_epoch = int(state.get("epoch", 0))
                global_step = int(state.get("global_step", 0))

        history: list[dict[str, float]] = []
        skipped_steps = 0
        self.model.train()
        optimizer.zero_grad()

        for epoch in range(start_epoch, self.cfg.epochs):
            epoch_losses: list[float] = []
            for step, batch in enumerate(train_loader):
                batch = self._move_batch(batch)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_fp16):
                    loss, metrics = self.compute_stage_loss(batch)
                    scaled_loss = loss / max(1, self.cfg.grad_accum_steps)
                self.scaler.scale(scaled_loss).backward()
                epoch_losses.append(float(loss.detach().cpu()))

                if (step + 1) % self.cfg.grad_accum_steps == 0 or (step + 1) == len(train_loader):
                    self.scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip_norm)
                    prev_scale = self.scaler.get_scale() if self.use_fp16 else 1.0
                    self.scaler.step(optimizer)
                    self.scaler.update()
                    if self.use_fp16 and self.scaler.get_scale() < prev_scale:
                        skipped_steps += 1
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1
                    if global_step % 50 == 0:
                        logger.info(
                            "step=%d loss=%.4f grad_scale=%.1f amp_skipped_steps=%d",
                            global_step,
                            epoch_losses[-1],
                            self.scaler.get_scale() if self.use_fp16 else 1.0,
                            skipped_steps,
                        )

            epoch_summary = {
                "epoch": epoch + 1,
                "train_loss": sum(epoch_losses) / max(1, len(epoch_losses)),
                "global_step": global_step,
                "amp_skipped_steps": skipped_steps,
                "grad_scale": float(self.scaler.get_scale() if self.use_fp16 else 1.0),
            }
            if val_loader is not None:
                epoch_summary.update(self.evaluate(val_loader))
            history.append(epoch_summary)

        ckpt_path = save_checkpoint(
            self.output_dir / self.cfg.stage,
            model=self.model,
            optimizer=optimizer,
            scheduler=scheduler,
            stage=self.cfg.stage,
            epoch=self.cfg.epochs,
            global_step=global_step,
            metrics={"history": history},
        )
        return {"checkpoint_dir": str(ckpt_path), "history": history}
