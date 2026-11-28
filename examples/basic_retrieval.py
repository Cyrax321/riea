"""Basic end-to-end semantic retrieval example using RIAEmbedder."""

from ria import RIAConfig, RIAEmbedder, RIAModel
from ria.data.collator import HashTokenizer


def main() -> None:
    # For a published checkpoint, use:
    # model = RIAEmbedder.from_pretrained("YOUR_ORGANIZATION/RIA-Base-307M")
    cfg = RIAConfig.mini_test()
    raw_model = RIAModel(cfg, init_from_pretrained=False)
    tokenizer = HashTokenizer(vocab_size=cfg.vocab_size, max_length=cfg.max_position_embeddings)
    model = RIAEmbedder(raw_model, tokenizer, device="cpu")

    query_vector = model.encode_query("How does semantic retrieval work?")
    document_vectors = model.encode_documents([
        "Semantic retrieval uses vector representations.",
        "Neural networks can learn contextual embeddings.",
    ])
    scores = model.similarity(query_vector, document_vectors)
    print("Query shape:", tuple(query_vector.shape))
    print("Document shapes:", tuple(document_vectors.shape))
    print("Similarity scores:", scores.tolist())


if __name__ == "__main__":
    main()
