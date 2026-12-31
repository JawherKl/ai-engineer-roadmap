# Month 4 Mini-Project — RAG Document QA

A local retrieval-augmented question-answering application over a small fictional SaaS help-center knowledge base. It follows the complete RAG workflow: source ingestion, chunking, embeddings, vector search, evidence-constrained prompt construction, answer generation and retrieval evaluation.

```bash
cd mini-project/rag_document_qa
python ../run_rag.py --rebuild --question "How long are audit logs retained?"
python ../evaluate_rag.py
```

See `rag_document_qa/README.md` for architecture, model-backed mode, data assumptions, expected artifacts and extension points.
