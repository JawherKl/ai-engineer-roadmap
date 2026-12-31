# Reusable Month 4 Implementations

This folder documents the reusable components used by the RAG mini-project and the learning modules.

| Component | Location | Purpose |
|---|---|---|
| Vocabulary tokenizer | `01-nlp-basics-attention/tokenization.py` | IDs, special tokens, padding and masks |
| Character BPE | `01-nlp-basics-attention/bpe_tokenizer.py` | Inspect pair merges from first principles |
| Multi-head attention | `01-nlp-basics-attention/attention.py` | Scaled dot-product attention and causal masking |
| Transformer teaching models | `02-transformers-bert-gpt/tiny_transformer.py` | BERT-like encoder and GPT-like decoder |
| Chunking | `04-vector-databases-rag/chunking.py` | Bounded text chunks with overlap |
| Embedding adapters | `04-vector-databases-rag/embeddings.py` | Offline feature hashing or semantic SentenceTransformers |
| Vector stores | `04-vector-databases-rag/vector_store.py` | Exact cosine NumPy and optional FAISS |
| Provider adapters | `chroma_store.py`, `pinecone_store.py` | Local Chroma and managed Pinecone |
| Retrieval metrics | `implementations/rag_evaluation.py` | Hit@k, Recall@k and MRR |

**Design contract:** embedding dimension, model identity, normalization and preprocessing must match between indexing and querying. Every record retains its document ID and metadata. A provider adapter should preserve those identifiers and expose scores in a documented similarity convention.
