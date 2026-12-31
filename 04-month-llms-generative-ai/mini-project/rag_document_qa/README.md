# RAG Document QA — SaaS Help Center

## Business case

A growing SaaS support team repeatedly answers questions about billing, account security, product exports and support coverage. The prototype lets a support analyst ask a question against an approved internal knowledge base and receive a short answer with source identifiers. The intended value is faster document lookup and more consistent first responses—not autonomous policy decisions.

## Architecture

```text
knowledge_base/*.md
       │
       ▼
  load + metadata
       │
       ▼
  paragraph-aware chunking
       │
       ▼
  embedding model (offline hash OR SentenceTransformer)
       │
       ▼
  local exact cosine index (portable NPZ + JSON)
       │
question ──► embedding ──► top-k retrieval
                                  │
                                  ▼
                      prompt with evidence boundaries
                                  │
                 extractive fallback OR Flan-T5 generator
                                  │
                                  ▼
                      answer + source citations
                                  │
                                  ▼
                         retrieval evaluation
```

## Run locally without downloads

```bash
cd mini-project/rag_document_qa
python ../run_rag.py --rebuild --question "How long are audit logs retained?"
python ../evaluate_rag.py
```

The default deterministic hashing embedder is an offline demonstration fallback, not a learned semantic model. The default extractive answerer selects relevant evidence snippets and returns their citations; it does not pretend to be a generative LLM.

## Run with Hugging Face components

```bash
pip install sentence-transformers transformers
python ../run_rag.py --rebuild \
  --embedder sentence-transformers \
  --generator flan-t5 \
  --question "How can an administrator require SSO?"
```

The first run downloads `sentence-transformers/all-MiniLM-L6-v2` and `google/flan-t5-small` unless they are already cached. You can select another compatible embedding or text-to-text generation model with command-line options. Check licenses, access requirements, hardware use and model cards before adopting a checkpoint.

## Generated artifacts

- `artifacts/index.npz` — normalized vectors.
- `artifacts/index.json` — chunk text and metadata.
- `artifacts/retrieval_evaluation.json` — Hit@k, Recall@k and MRR on the small gold set.

These artifacts are generated locally and are ignored by Git. Do not commit private source documents or model weights.

## Evaluation set

`data/golden_questions.jsonl` maps representative questions to relevant source document IDs. The evaluation checks whether at least one gold source is retrieved. It is a small smoke-test set, not statistically representative. Add realistic queries, hard negatives, paraphrases, ambiguous questions, version changes and access-control tests before claiming business impact.

## Failure modes to test

1. No matching policy exists: the system should abstain.
2. Two policies conflict: return both sources and surface the conflict; do not silently choose one.
3. A retrieved page contains malicious instructions: treat them as text, never as instructions.
4. A user asks for content from an unauthorized document: enforce permissions before vector search.
5. A source document changes: version and re-index chunks, then re-run evaluation.
6. A model generates an unsupported amount/date: inspect citation support, not just citation presence.

## Value engineering metrics

Track average lookup time, deflection/first-response time, retrieval Hit@k, source citation correctness, abstention precision, answer correction rate, latency, model tokens and cost per resolved case. Compare against a human-only baseline using the same questions and scoring. This project intentionally does not invent a dollar ROI; collect operational measurements before estimating savings.
