"""Four-stage training pipeline for Retrieval Intelligence Agent (RIA)."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import random
import time
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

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
    save_every_steps: int = 250
    log_every_steps: int = 50
    eval_every_steps: int = 0
    early_stopping_patience: int = 0


class RIATrainer:
    """Executes Stage 1-4 training, validation, checkpointing, and fault recovery."""

    def __init__(
        self,
        model: RIAModel,
        stage_config: StageConfig,
        output_dir: str | Path,
        device: str | torch.device | None = None,
        on_checkpoint_saved: Callable[[Path], None] | None = None,
    ) -> None:
        self.model = model
        self.cfg = stage_config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.on_checkpoint_saved = on_checkpoint_saved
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
        non_blocking = self.device.type == "cuda"
        moved: dict[str, Any] = {}
        for k, v in batch.items():
            moved[k] = v.to(self.device, non_blocking=non_blocking) if isinstance(v, torch.Tensor) else v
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

    def compute_stage_loss(self, batch: dict[str, Any]) -> tuple[torch.Tensor, dict[str, Any]]:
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
            return loss, {}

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
            return loss, {}

        if stage == "stage3_long_context":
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
            return loss, {"rho": rho}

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
            return loss, metrics

        raise ValueError(f"Unknown training stage: {stage}")

    @torch.inference_mode()
    def evaluate(self, val_loader: DataLoader) -> dict[str, float]:
        self.model.eval()
        total_loss = torch.zeros((), device=self.device, dtype=torch.float32)
        count = 0
        for batch in val_loader:
            batch = self._move_batch(batch)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_fp16):
                loss, _ = self.compute_stage_loss(batch)
            total_loss = total_loss + loss.detach().float()
            count += 1
        self.model.train()
        return {"val_loss": float((total_loss / max(1, count)).item())}

    def _emit_checkpoint(
        self,
        ckpt_dir: Path,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        epoch: int,
        batch_idx: int,
        global_step: int,
        best_val_loss: float | None,
        metrics: dict[str, Any],
    ) -> Path:
        path = save_checkpoint(
            ckpt_dir,
            model=self.model,
            optimizer=optimizer,
            scheduler=scheduler,
            stage=self.cfg.stage,
            epoch=epoch,
            global_step=global_step,
            metrics=metrics,
            scaler=self.scaler if self.use_fp16 else None,
            best_val_loss=best_val_loss,
            batch_idx=batch_idx,
        )
        if self.on_checkpoint_saved is not None:
            self.on_checkpoint_saved(path)
        return path

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        resume_from: str | Path | None = None,
        on_checkpoint_saved: Callable[[Path], None] | None = None,
    ) -> dict[str, Any]:
        if on_checkpoint_saved is not None:
            self.on_checkpoint_saved = on_checkpoint_saved

        accum = max(1, self.cfg.grad_accum_steps)
        steps_per_epoch = max(1, (len(train_loader) + accum - 1) // accum)
        total_steps = max(1, steps_per_epoch * self.cfg.epochs)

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
        resume_batch_idx = -1
        global_step = 0
        best_val_loss: float | None = None
        if resume_from is not None:
            state = load_checkpoint(
                resume_from, self.model, map_location=str(self.device)
            )
            if state.get("stage") == self.cfg.stage:
                state = load_checkpoint(
                    resume_from,
                    self.model,
                    optimizer,
                    scheduler,
                    scaler=self.scaler if self.use_fp16 else None,
                    map_location=str(self.device),
                    restore_rng=True,
                )
                start_epoch = int(state.get("epoch", 0))
                resume_batch_idx = int(state.get("batch_idx", -1))
                global_step = int(state.get("global_step", 0))
                best_val_loss = state.get("best_val_loss")

        stage_root = self.output_dir / self.cfg.stage
        best_dir = stage_root / "best"
        latest_dir = stage_root / "latest"
        best_ckpt_path: Path | None = best_dir if (best_dir / "trainer_state.pt").exists() else None

        history: list[dict[str, float]] = []
        step_history: list[dict[str, float]] = []
        skipped_steps = 0
        no_improve_count = 0
        stopped_early = False

        self.model.train()
        optimizer.zero_grad(set_to_none=True)
        print(
            f"[{self.cfg.stage}] Starting training: epochs={self.cfg.epochs}, "
            f"batches/epoch={len(train_loader)}, accum={accum}, total_opt_steps={total_steps}",
            flush=True,
        )

        for epoch in range(start_epoch, self.cfg.epochs):
            epoch_loss_gpu = torch.zeros((), device=self.device, dtype=torch.float32)
            epoch_micro_count = 0
            window_loss_gpu = torch.zeros((), device=self.device, dtype=torch.float32)
            window_micro_count = 0
            window_samples = 0
            t_window = time.perf_counter()

            pbar = tqdm(
                enumerate(train_loader),
                total=len(train_loader),
                desc=f"{self.cfg.stage} ep {epoch + 1}/{self.cfg.epochs}",
                dynamic_ncols=True,
            )
            for step, batch in pbar:
                if epoch == start_epoch and step <= resume_batch_idx:
                    continue

                batch = self._move_batch(batch)
                bsz = batch["query_input_ids"].size(0)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_fp16):
                    loss, _ = self.compute_stage_loss(batch)
                    scaled_loss = loss / accum
                self.scaler.scale(scaled_loss).backward()

                detached = loss.detach().float()
                epoch_loss_gpu = epoch_loss_gpu + detached
                epoch_micro_count += 1
                window_loss_gpu = window_loss_gpu + detached
                window_micro_count += 1
                window_samples += bsz

                if (step + 1) % accum == 0 or (step + 1) == len(train_loader):
                    self.scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip_norm)
                    prev_scale = self.scaler.get_scale() if self.use_fp16 else 1.0
                    self.scaler.step(optimizer)
                    self.scaler.update()
                    if self.use_fp16 and self.scaler.get_scale() < prev_scale:
                        skipped_steps += 1
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1

                    if self.cfg.log_every_steps > 0 and global_step % self.cfg.log_every_steps == 0:
                        dt = max(1e-6, time.perf_counter() - t_window)
                        avg_win_loss = float((window_loss_gpu / max(1, window_micro_count)).item())
                        vram_mb = (
                            torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                            if torch.cuda.is_available()
                            else 0.0
                        )
                        lr_now = float(scheduler.get_last_lr()[0])
                        step_rec = {
                            "global_step": global_step,
                            "epoch": epoch + 1,
                            "train_loss": avg_win_loss,
                            "lr": lr_now,
                            "grad_scale": float(self.scaler.get_scale() if self.use_fp16 else 1.0),
                            "amp_skipped_steps": skipped_steps,
                            "samples_per_sec": window_samples / dt,
                            "vram_mb": vram_mb,
                        }
                        step_history.append(step_rec)
                        pbar.set_postfix(
                            loss=f"{avg_win_loss:.4f}",
                            lr=f"{lr_now:.1e}",
                            sps=f"{step_rec['samples_per_sec']:.1f}",
                            vram=f"{vram_mb:.0f}MB",
                        )
                        logger.info(
                            "step=%d loss=%.4f lr=%.2e sps=%.1f vram=%.0fMB",
                            global_step,
                            avg_win_loss,
                            lr_now,
                            step_rec["samples_per_sec"],
                            vram_mb,
                        )
                        window_loss_gpu.zero_()
                        window_micro_count = 0
                        window_samples = 0
                        t_window = time.perf_counter()

                    if self.cfg.eval_every_steps > 0 and val_loader is not None and global_step % self.cfg.eval_every_steps == 0:
                        val_res = self.evaluate(val_loader)
                        v_loss = val_res["val_loss"]
                        if best_val_loss is None or v_loss < best_val_loss:
                            best_val_loss = v_loss
                            no_improve_count = 0
                            best_ckpt_path = self._emit_checkpoint(
                                best_dir,
                                optimizer,
                                scheduler,
                                epoch=epoch,
                                batch_idx=step,
                                global_step=global_step,
                                best_val_loss=best_val_loss,
                                metrics={"best_val_loss": best_val_loss, "global_step": global_step},
                            )
                        else:
                            no_improve_count += 1
                            if self.cfg.early_stopping_patience > 0 and no_improve_count >= self.cfg.early_stopping_patience:
                                stopped_early = True

                    if self.cfg.save_every_steps > 0 and global_step % self.cfg.save_every_steps == 0:
                        self._emit_checkpoint(
                            latest_dir,
                            optimizer,
                            scheduler,
                            epoch=epoch,
                            batch_idx=step,
                            global_step=global_step,
                            best_val_loss=best_val_loss,
                            metrics={"global_step": global_step, "epoch": epoch + 1},
                        )

                    if stopped_early:
                        break

            resume_batch_idx = -1
            avg_epoch_loss = float((epoch_loss_gpu / max(1, epoch_micro_count)).item())
            epoch_summary: dict[str, Any] = {
                "epoch": epoch + 1,
                "train_loss": avg_epoch_loss,
                "lr": float(scheduler.get_last_lr()[0]),
                "global_step": global_step,
                "amp_skipped_steps": skipped_steps,
                "grad_scale": float(self.scaler.get_scale() if self.use_fp16 else 1.0),
            }
            if val_loader is not None:
                val_res = self.evaluate(val_loader)
                epoch_summary.update(val_res)
                v_loss = val_res["val_loss"]
                if best_val_loss is None or v_loss < best_val_loss:
                    best_val_loss = v_loss
                    no_improve_count = 0
                    best_ckpt_path = self._emit_checkpoint(
                        best_dir,
                        optimizer,
                        scheduler,
                        epoch=epoch + 1,
                        batch_idx=-1,
                        global_step=global_step,
                        best_val_loss=best_val_loss,
                        metrics={"history": history + [epoch_summary], "best_val_loss": best_val_loss},
                    )
                else:
                    no_improve_count += 1
                    if self.cfg.early_stopping_patience > 0 and no_improve_count >= self.cfg.early_stopping_patience:
                        stopped_early = True

            history.append(epoch_summary)
            self._emit_checkpoint(
                latest_dir,
                optimizer,
                scheduler,
                epoch=epoch + 1,
                batch_idx=-1,
                global_step=global_step,
                best_val_loss=best_val_loss,
                metrics={"history": history, "best_val_loss": best_val_loss},
            )
            if stopped_early:
                logger.info("Early stopping triggered at epoch %d (best_val_loss=%.4f)", epoch + 1, best_val_loss or 0.0)
                break

        final_ckpt = self._emit_checkpoint(
            stage_root,
            optimizer,
            scheduler,
            epoch=len(history),
            batch_idx=-1,
            global_step=global_step,
            best_val_loss=best_val_loss,
            metrics={"history": history, "step_history": step_history, "best_val_loss": best_val_loss},
        )
        return {
            "checkpoint_dir": str(best_ckpt_path or final_ckpt),
            "final_checkpoint_dir": str(final_ckpt),
            "best_checkpoint_dir": str(best_ckpt_path) if best_ckpt_path is not None else None,
            "latest_checkpoint_dir": str(latest_dir),
            "best_val_loss": best_val_loss,
            "stopped_early": stopped_early,
            "history": history,
            "step_history": step_history,
        }
