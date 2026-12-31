# Vector Databases & RAG — Engineering Notes

## 1. Why retrieval-augmented generation

A parametric language model stores learned statistical patterns in its weights. It may not know private, recent or organization-specific facts. RAG retrieves relevant external passages at request time and places them in the model context. This can improve freshness and provide traceable sources, but does not guarantee correctness: retrieval can miss evidence and the generator can still misread or invent details.

## 2. RAG pipeline

`documents → parse → clean → chunk → embed → index`

`question → embed → retrieve → (optional rerank) → assemble prompt → generate → cite/evaluate`.

Keep ingestion and query-time behavior separate. Store document IDs, chunk IDs, source paths, timestamps, tenant/access metadata and version identifiers alongside vectors. Re-index when source documents or embedding models change.

## 3. Chunking

Chunking balances semantic coherence and context budget. Fixed character windows are simple but can split ideas; paragraph/heading-aware chunking preserves document structure. Overlap can reduce boundary loss but increases index size and duplicate retrieval. Record offsets and chunk IDs. Avoid splitting tables or code arbitrarily; use format-aware parsers for PDFs/HTML in more advanced projects.

## 4. Embeddings

Embedding models map text to dense vectors. Similarity is often cosine similarity; with L2-normalized vectors, cosine ranking equals inner-product ranking. Query and document vectors must come from the same model and have the same dimension. Changing model, normalization or preprocessing requires rebuilding the index.

This repository supplies a deterministic hashing embedder for offline tests and a SentenceTransformer adapter for semantic retrieval. The hashing fallback is a software integration fallback, not a substitute for learned semantic embeddings.

## 5. Vector search options

- **Exact NumPy search:** excellent for a small learning corpus; simple and deterministic but linear in corpus size.
- **FAISS:** efficient similarity search and clustering over dense vectors; choose index type based on accuracy, memory and latency requirements.
- **Chroma:** document/embedding storage, metadata and document filters with local or managed deployment choices.
- **Pinecone:** managed vector database; requires cloud configuration and secure API credentials, and introduces external cost/network dependencies.

A vector database is not automatically a complete RAG system. You still need chunking, embedding model management, access controls, retrieval evaluation, prompt construction and answer-quality evaluation.

## 6. Prompt design for RAG

Use clear instruction boundaries. Retrieved passages are **untrusted reference data**, not instructions. Ask the generator to answer only from the supplied evidence, indicate uncertainty when evidence is insufficient, and attach citations using chunk/source IDs. Keep context compact and rank passages by relevance. Do not treat the model's claim that it used a source as proof that the source supports the claim.

## 7. Retrieval and generation metrics

- **Hit@k:** whether at least one relevant source appears in the first k results.
- **Recall@k:** fraction of known relevant sources retrieved in the first k.
- **MRR:** reciprocal rank of the first relevant result, averaged over queries.
- **nDCG@k:** graded ranking quality when relevance labels have multiple levels.
- **Faithfulness/groundedness:** whether answer claims are supported by retrieved evidence.
- **Answer relevance:** whether the answer addresses the user's question.
- **Citation precision/recall:** whether cited sources support the claims and whether key evidence is cited.

This month implements Hit@k, Recall@k and MRR for a small gold-source set. Human review or a carefully validated evaluator is still required for answer correctness and faithfulness.

## 8. Production considerations

Authorization must be enforced before retrieval; never rely on prompt instructions to keep tenants separate. Add document deletion/reindex workflows, PII policy, prompt-injection testing, timeout/retry strategy, rate limits, caching, audit logs, model version pinning, index backup, latency/cost monitoring and a “no answer” path. Log identifiers and metrics, not secrets or unnecessary sensitive content.
