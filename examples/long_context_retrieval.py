"""Long-context retrieval example demonstrating ML-ATC compression ratios."""

from ria import RIAConfig, RIAEmbedder, RIAModel
from ria.data.collator import HashTokenizer


def main() -> None:
    cfg = RIAConfig.mini_test()
    model = RIAEmbedder(
        RIAModel(cfg, init_from_pretrained=False),
        HashTokenizer(vocab_size=cfg.vocab_size, max_length=512),
    )

    long_doc = " ".join(["semantic retrieval vector index compression"] * 30)
    qv = model.encode_query("semantic retrieval compression")
    for rho in [1.0, 0.5, 0.33]:
        dv = model.encode_documents([long_doc], compression_ratio=rho)
        sim = model.similarity(qv, dv)
        print(f"compression_ratio={rho} -> score={sim.item():.4f}")


if __name__ == "__main__":
    main()
