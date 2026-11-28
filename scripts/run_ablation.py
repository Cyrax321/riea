"""Controlled A/B ablation comparing Baseline vs. RIA Novel Inventions."""

from __future__ import annotations

import json
from torch.utils.data import DataLoader

from ria.data.collator import HashTokenizer, RetrievalCollator
from ria.data.datasets import RetrievalDataset, generate_synthetic_retrieval_dataset
from ria.evaluation.beir import evaluate_biencoder_retrieval
from ria.inference.embedder import RIAEmbedder
from ria.models.configuration import RIAConfig
from ria.models.ria_model import RIAModel
from ria.training.trainer import RIATrainer, StageConfig


def build_eval_suite(num_queries: int = 32, seed: int = 777):
    recs = generate_synthetic_retrieval_dataset(num_samples=num_queries, teacher_dim=128, seed=seed)
    queries = {f"q{i}": r["query"] for i, r in enumerate(recs)}
    corpus = {}
    qrels = {}
    for i, r in enumerate(recs):
        pid = f"p{i}"
        nid = f"n{i}"
        corpus[pid] = r["positive"]
        corpus[nid] = r["negatives"][0]
        qrels[f"q{i}"] = {pid: 1.0}
    return queries, corpus, qrels


def run_variant(name: str, pooling_mode: str, stage_list: list[str], epochs: int = 4) -> dict:
    cfg = RIAConfig.mini_test()
    cfg.pooling_mode = pooling_mode
    model = RIAModel(cfg, init_from_pretrained=False)
    tok = HashTokenizer(vocab_size=cfg.vocab_size, max_length=128)

    train_recs = generate_synthetic_retrieval_dataset(num_samples=96, teacher_dim=cfg.teacher_dim, seed=42)
    ds = RetrievalDataset(train_recs, commercial_only=True)
    loader = DataLoader(ds, batch_size=16, shuffle=True, collate_fn=RetrievalCollator(tok, max_length=128))

    for st in stage_list:
        trainer = RIATrainer(
            model=model,
            stage_config=StageConfig(stage=st, epochs=epochs, lr=1e-3),
            output_dir=f"artifacts/ablation/{name}",
        )
        trainer.train(loader)

    embedder = RIAEmbedder(model, tok, device="cpu")
    queries, corpus, qrels = build_eval_suite()

    return {
        "fp32_64d_rho1.0": evaluate_biencoder_retrieval(embedder, queries, corpus, qrels, k=5, output_dim=64, compression_ratio=1.0, precision="fp32"),
        "fp32_32d_rho0.5": evaluate_biencoder_retrieval(embedder, queries, corpus, qrels, k=5, output_dim=32, compression_ratio=0.5, precision="fp32"),
        "int8_32d_rho0.5": evaluate_biencoder_retrieval(embedder, queries, corpus, qrels, k=5, output_dim=32, compression_ratio=0.5, precision="int8"),
        "bin_32d_rho0.5": evaluate_biencoder_retrieval(embedder, queries, corpus, qrels, k=5, output_dim=32, compression_ratio=0.5, precision="binary"),
    }


def main() -> None:
    baseline = run_variant(
        "baseline_mean_no_mrl",
        pooling_mode="mean",
        stage_list=["stage2_contrastive"],
        epochs=4,
    )
    ria_full = run_variant(
        "ria_inventions_full",
        pooling_mode="salience_hybrid",
        stage_list=["stage2_contrastive", "stage3_long_context", "stage4_mrl_qat"],
        epochs=3,
    )
    print(json.dumps({"baseline": baseline, "ria_inventions": ria_full}, indent=2))


if __name__ == "__main__":
    main()
