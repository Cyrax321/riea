# RIA Experiment Log

This file tracks all executed experiments (`EXP-001` through `EXP-007`). Only directly observed, reproduced results are recorded here.

---

## EXP-000: Local Pipeline & Miniature Synthetic Validation (2026-11-27)

- **Hardware & Environment:** Apple Silicon `arm64` (8 GB RAM, CPU), Python 3.13.5, PyTorch 2.15.0, Transformers 5.24.1, ONNX Runtime 1.32.0.
- **Configuration:** `RIAConfig.mini_test()` (8 ModernBERT layers, hidden_size=64, ML-ATC at layer 3, MRL `[64, 32, 16]`, teacher_dim=128), `stage2_contrastive` (InfoNCE + ScoreMatrixKL), 96 train / 24 val synthetic pairs, 6 epochs, batch_size=16, lr=1e-3.
- **Observed Training & Validation Loss:**
  - Epoch 1: `train_loss = 0.3265`, `val_loss = 0.0454`
  - Epoch 2: `train_loss = 0.0917`, `val_loss = 0.0129`
  - Epoch 3: `train_loss = 0.0113`, `val_loss = 0.0024`
  - Epoch 4: `train_loss = 0.0036`, `val_loss = 0.0006`
  - Epoch 5: `train_loss = 0.0015`, `val_loss = 0.0004`
  - Epoch 6: `train_loss = 0.0011`, `val_loss = 0.0004`
- **Observed ONNX Export & CPU Benchmark (seq_len=128, 15 iterations):**
  - `pytorch_fp32`: p50 = `2.92 ms`, peak RSS = `362.8 MB`
  - `onnx_fp32`: p50 = `2.38 ms`, disk = `1.72 MB`, peak RSS = `384.5 MB`
  - `onnx_int8`: p50 = `2.52 ms`, disk = `0.71 MB`, peak RSS = `384.8 MB`
- **Engineering Test Suite:** `pytest` — 9/9 passed (encoder, ML-ATC compression, dual-geometry distillation, MRL, INT8/Binary STE & bit-packing, 4-stage training & resume, `RIAEmbedder`, ONNX parity).

---

## EXP-001 to EXP-007 (Pending Multi-GPU H100/A100 Compute)

Full-scale baseline reproduction (`EXP-001`), 15M/4M dataset curation (`EXP-002`), and `RIA-Base-307M` / `RIA-Tiny-140M` training (`EXP-003`–`EXP-007`) require multi-GPU compute (estimated ~780–900 H100 GPU-hours in the blueprint) and have not yet been executed on this 8 GB local machine.
