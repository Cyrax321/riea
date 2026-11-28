"""Multilingual and Matryoshka-truncated retrieval example."""

from ria import RIAConfig, RIAEmbedder, RIAModel
from ria.data.collator import HashTokenizer


def main() -> None:
    cfg = RIAConfig.mini_test()
    model = RIAEmbedder(
        RIAModel(cfg, init_from_pretrained=False),
        HashTokenizer(vocab_size=cfg.vocab_size),
    )

    queries = [
        "What is dense retrieval?",
        "Qu'est-ce que la recherche sémantique?",
    ]
    docs = [
        "Dense retrieval maps text to continuous vectors.",
        "La recherche sémantique utilise des vecteurs denses.",
    ]
    for dim in [64, 32, 16]:
        qv = model.encode_query(queries, output_dim=dim, precision="int8")
        dv = model.encode_documents(docs, output_dim=dim, precision="int8")
        print(f"Dim {dim} INT8 similarity matrix:\n{model.similarity(qv, dv)}")


if __name__ == "__main__":
    main()
