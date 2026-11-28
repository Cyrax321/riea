# Dataset Analysis & License Governance

## Commercial-Safe vs. Academic-Only Partitioning

RIA enforces strict separation between **commercial-safe (Apache 2.0 compatible)** datasets and **non-commercial academic** datasets:

| Dataset | License | Commercial Safe? | Pipeline Role |
| :--- | :--- | :---: | :--- |
| `sentence-transformers/quantized-retrieval-data` | Apache 2.0 / source-inherited | Yes (audited) | Stage 4 MRL-QAT |
| `sentence-transformers/parallel-sentences-opus-100` | OPUS open | Yes | Stage 1 cross-lingual |
| `sentence-transformers/embedding-training-data` | Mixed per-file | Allowlist only (StackExchange, CodeSearchNet, NQ, SQuAD, TriviaQA, SPECTER, SciDOCS) | Stage 1 & 2 |
| `Shitao/bge-m3-data` | Mixed open research | Requires per-shard audit | Stage 2 multilingual |
| `sentence-transformers/NanoBEIR-en` | Apache 2.0 | Validation only (never train) | Validation proxy |
| `sentence-transformers/msmarco` | MS MARCO Non-Commercial | **No** | Academic ablation only |
| `unicamp-dl/mmarco` | MS MARCO Non-Commercial | **No** | Academic ablation only |

## Contamination & Deduplication Controls

- **Exact Deduplication:** SHA-256 over normalized Unicode (NFKC, lowercased, whitespace-collapsed) query and document strings.
- **Near-Duplicate Filtering:** Token 5-gram Jaccard / MinHash filtering with threshold 0.85.
- **Evaluation Leakage Prevention:** All BEIR, MTEB, RTEB, MIRACL, and LoCo queries and corpus documents are hashed into a bloom/set filter and strictly excluded from training shards.
