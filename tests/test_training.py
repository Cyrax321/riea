"""Tests for 4-stage training pipeline, checkpointing, data filtering, and mining."""

from torch.utils.data import DataLoader

from ria.data.collator import HashTokenizer, RetrievalCollator
from ria.data.datasets import RetrievalDataset, generate_synthetic_retrieval_dataset
from ria.data.deduplication import ContaminationAndDedupFilter
from ria.data.hard_negative_mining import filter_topk_perc_pos
from ria.data.preprocessing import is_commercial_safe
from ria.models.configuration import RIAConfig
from ria.models.ria_model import RIAModel
from ria.training.trainer import RIATrainer, StageConfig


def test_license_dedup_and_topk_perc_pos():
    assert is_commercial_safe("apache-2.0", "synthetic")
    assert not is_commercial_safe("ms-marco-non-commercial", "msmarco")
    assert not is_commercial_safe("cc-by-nc-4.0", "jina")

    dedup = ContaminationAndDedupFilter(eval_texts=["leaked query text"])
    assert dedup.is_contaminated("Leaked   query text")
    assert not dedup.is_contaminated("clean training query")

    negs, scores = filter_topk_perc_pos(
        positive_score=0.90,
        candidate_texts=["false_neg", "hard_same", "hard_cross"],
        candidate_scores=[0.88, 0.70, 0.65],
        candidate_langs=["en", "en", "fr"],
        query_lang="en",
        perc_threshold=0.95,  # cutoff = 0.855
        max_negatives=2,
        cross_lingual_ratio=0.5,
    )
    assert "false_neg" not in negs
    assert set(negs) == {"hard_same", "hard_cross"}


def test_four_stages_and_resume(tmp_path):
    cfg = RIAConfig.mini_test()
    model = RIAModel(cfg, init_from_pretrained=False)
    tok = HashTokenizer(vocab_size=cfg.vocab_size, max_length=64)
    records = generate_synthetic_retrieval_dataset(num_samples=32, teacher_dim=cfg.teacher_dim)
    ds = RetrievalDataset(records, commercial_only=True, deduplicate=True)
    loader = DataLoader(ds, batch_size=8, shuffle=True, collate_fn=RetrievalCollator(tok, max_length=64))

    prev_ckpt = None
    for stage in [
        "stage1_alignment",
        "stage2_contrastive",
        "stage3_long_context",
        "stage4_mrl_qat",
    ]:
        trainer = RIATrainer(
            model=model,
            stage_config=StageConfig(stage=stage, epochs=2, lr=1e-3),
            output_dir=tmp_path,
        )
        res = trainer.train(loader, val_loader=loader, resume_from=prev_ckpt)
        assert len(res["history"]) == 2
        prev_ckpt = res["checkpoint_dir"]

    # Verify reloaded model produces valid embeddings
    reloaded = RIAModel.from_pretrained(prev_ckpt)
    batch = next(iter(loader))
    out = reloaded(batch["query_input_ids"], batch["query_attention_mask"])
    assert out["embeddings"].shape == (8, cfg.hidden_size)


def test_mid_epoch_checkpoint_resume_and_best_selection(tmp_path):
    cfg = RIAConfig.mini_test()
    model = RIAModel(cfg, init_from_pretrained=False)
    tok = HashTokenizer(vocab_size=cfg.vocab_size, max_length=64)
    records = generate_synthetic_retrieval_dataset(num_samples=24, teacher_dim=cfg.teacher_dim)
    ds = RetrievalDataset(records, commercial_only=True)
    loader = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=RetrievalCollator(tok, max_length=64))

    saved_paths = []
    trainer = RIATrainer(
        model=model,
        stage_config=StageConfig(stage="stage2_contrastive", epochs=1, lr=1e-3, save_every_steps=1, log_every_steps=1),
        output_dir=tmp_path,
        on_checkpoint_saved=lambda p: saved_paths.append(str(p)),
    )
    res = trainer.train(loader, val_loader=loader)
    assert res["best_checkpoint_dir"] is not None
    assert (tmp_path / "stage2_contrastive" / "latest" / "trainer_state.pt").exists()
    assert (tmp_path / "stage2_contrastive" / "best" / "trainer_state.pt").exists()
    assert len(saved_paths) >= 3

    # Resume from latest checkpoint and run 1 more epoch
    trainer2 = RIATrainer(
        model=RIAModel(cfg, init_from_pretrained=False),
        stage_config=StageConfig(stage="stage2_contrastive", epochs=2, lr=1e-3, save_every_steps=1),
        output_dir=tmp_path,
    )
    res2 = trainer2.train(loader, val_loader=loader, resume_from=res["latest_checkpoint_dir"])
    assert len(res2["history"]) == 1  # only epoch 2 ran after resuming from epoch 1


def test_variants_export_and_plotting(tmp_path):
    from ria.evaluation.plotting import plot_efficiency_vs_quality, plot_training_curves
    from ria.export.variants import export_and_verify_variants

    cfg = RIAConfig.mini_test()
    model = RIAModel(cfg, init_from_pretrained=False)
    tok = HashTokenizer(vocab_size=cfg.vocab_size, max_length=32)

    report = export_and_verify_variants(model, tok, tmp_path / "variants", seq_len=16)
    slug = cfg.model_name
    assert slug in report and report[slug]["finite"] is True and report[slug]["size_mb"] > 0
    for suffix in ("fp16", "onnx-fp32", "onnx-int8"):
        k = f"{slug}-{suffix}"
        assert k in report
        assert report[k]["finite"] is True
        assert report[k]["size_mb"] > 0
    k_int8 = f"{slug}-int8"
    assert k_int8 in report and report[k_int8]["finite"] is True

    p1 = plot_training_curves(
        [{"global_step": 1, "train_loss": 1.2, "val_loss": 1.1}, {"global_step": 2, "train_loss": 0.9, "val_loss": 0.95}],
        tmp_path / "training_curves.png",
    )
    p2 = plot_efficiency_vs_quality(report, tmp_path / "efficiency.png")
    assert p1.exists() and p1.stat().st_size > 0
    assert p2.exists() and p2.stat().st_size > 0
