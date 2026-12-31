# Month 4 Verification Record

This record describes the local checks performed against the contents of this folder.

## Environment used

- Python 3.13
- PyTorch 2.10.0 (CPU)
- NumPy 2.3.5
- pytest 9.0.2

## Completed checks

| Check | Result |
|---|---|
| `python -m compileall -q .` | Passed |
| `pytest -q` | 15 passed |
| Tiny GPT short training smoke test (5 steps) | Completed; train and validation losses decreased during the smoke run |
| RAG ingestion | 5 Markdown documents → 10 chunks |
| RAG question-answer smoke test | Returned evidence excerpts with source IDs |
| Retrieval evaluation | Hit@4 1.0000, Recall@4 1.0000, MRR 0.9286 on 7 curated questions |
| Unrepresented query | Returned the insufficient-evidence response |

## Important interpretation

The retrieval evaluation set is small and hand-authored. Its metrics are a functional smoke test only; they do not demonstrate production retrieval quality, factual correctness, answer faithfulness, latency or business ROI. The extractive default is not an LLM. SentenceTransformer, Transformers, PEFT, FAISS, Chroma and Pinecone are optional integrations and were not installed in this execution environment, so those external integrations were syntax-checked but not service/model integration-tested.

## Re-run

```bash
cd 04-month-llms-generative-ai
python -m compileall -q .
pytest -q
python mini-project/run_rag.py --rebuild --question "How long are audit logs retained?"
python mini-project/evaluate_rag.py
```
