"""Tests for RIAEmbedder inference API, evaluation, and ONNX export parity."""

import torch

from ria.data.collator import HashTokenizer
from ria.evaluation.beir import evaluate_biencoder_retrieval
from ria.export.onnx import export_to_onnx, quantize_onnx_dynamic_int8, verify_onnx_parity
from ria.inference.embedder import RIAEmbedder
from ria.inference.similarity import binary_hamming_similarity
from ria.inference.quantized import to_packed_binary
from ria.models.configuration import RIAConfig
from ria.models.ria_model import RIAModel


def test_embedder_and_onnx_parity(tmp_path):
    cfg = RIAConfig.mini_test()
    model = RIAModel(cfg, init_from_pretrained=False)
    ckpt = model.save_pretrained(tmp_path / "ckpt")

    embedder = RIAEmbedder.from_pretrained(ckpt, use_fast_hash_tokenizer=True)
    q_vec = embedder.encode_query("How does semantic retrieval work?", output_dim=32)
    d_vecs = embedder.encode_documents(
        [
            "Semantic retrieval uses vector representations.",
            "Neural networks can learn contextual embeddings.",
        ],
        output_dim=32,
        compression_ratio=0.5,
    )
    assert q_vec.shape == (32,)
    assert d_vecs.shape == (2, 32)
    scores = embedder.similarity(q_vec, d_vecs)
    assert scores.shape == (2,)

    # Binary Hamming similarity check
    q_bin = to_packed_binary(q_vec.unsqueeze(0))
    d_bin = to_packed_binary(d_vecs)
    h_sim = binary_hamming_similarity(q_bin, d_bin, dim=32)
    assert h_sim.shape == (1, 2)

    # Evaluation harness check
    metrics = evaluate_biencoder_retrieval(
        embedder,
        queries={"q1": "semantic retrieval"},
        corpus={"d1": "semantic retrieval vector", "d2": "unrelated text"},
        qrels={"q1": {"d1": 1.0}},
        k=2,
    )
    assert "ndcg@2" in metrics

    # ONNX export + parity check at rho=1.0 and rho=0.5
    onnx_fp32 = export_to_onnx(model, tmp_path / "model_fp32.onnx", seq_len=16, compression_ratio=1.0)
    onnx_int8 = quantize_onnx_dynamic_int8(onnx_fp32, tmp_path / "model_int8.onnx")
    assert onnx_int8.exists()

    ids = torch.randint(1, cfg.vocab_size, (2, 20))
    mask = torch.ones((2, 20), dtype=torch.long)
    parity = verify_onnx_parity(model, onnx_fp32, ids, mask, atol=1e-4, compression_ratio=1.0)
    assert parity["within_tolerance"], f"ONNX parity (rho=1.0) failed: {parity}"

    onnx_comp = export_to_onnx(model, tmp_path / "model_rho05.onnx", seq_len=24, compression_ratio=0.5)
    ids_long = torch.randint(1, cfg.vocab_size, (2, 24))
    mask_long = torch.ones((2, 24), dtype=torch.long)
    parity_comp = verify_onnx_parity(model, onnx_comp, ids_long, mask_long, atol=1e-4, compression_ratio=0.5)
    assert parity_comp["within_tolerance"], f"ONNX parity (rho=0.5) failed: {parity_comp}"
