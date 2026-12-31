# Month 4 — LLMs & Generative AI

> **Goal:** understand the language-model stack from tokenization and embeddings to attention, Transformer families, Hugging Face workflows, parameter-efficient fine-tuning, prompt design, vector search and retrieval-augmented generation (RAG).

This month turns the neural-network foundations from Month 3 into practical LLM engineering. The primary deliverable is a document-question-answering RAG application over a small, version-controlled knowledge base. The code emphasizes evaluation, provenance, reproducibility and explicit fallbacks—not just a successful-looking chatbot response.

## Learning outcomes

- [ ] Explain tokenization, vocabulary construction, subword merges, embeddings and positional information.
- [ ] Implement scaled dot-product attention, masking and multi-head attention.
- [ ] Explain and distinguish encoder-only (BERT), decoder-only (GPT) and encoder-decoder (T5) models.
- [ ] Build a small Transformer teaching model and run pretrained Hugging Face inference.
- [ ] Load datasets, tokenize examples, use `Trainer`, and understand model/tokenizer artifacts.
- [ ] Explain full fine-tuning vs. PEFT and implement a LoRA training entrypoint.
- [ ] Design prompts with explicit task, context, constraints and output requirements.
- [ ] Build and query vector indexes using NumPy, FAISS, Chroma and Pinecone adapters.
- [ ] Build a RAG application with citations, abstention behavior and a retrieval evaluation report.

## Folder structure

```text
04-month-llms-generative-ai/
├── README.md
├── requirements.txt
├── requirements-optional.txt
├── 01-nlp-basics-attention/
│   ├── notes.md
│   ├── tokenization.py
│   ├── bpe_tokenizer.py
│   ├── embeddings.py
│   ├── attention.py
│   └── run_demo.py
├── 02-transformers-bert-gpt/
│   ├── notes.md
│   ├── tiny_transformer.py
│   ├── train_tiny_gpt.py
│   ├── pretrained_inference.py
│   └── model_families.py
├── 03-huggingface-ecosystem/
│   ├── notes.md
│   ├── pipeline_demo.py
│   ├── dataset_tokenization.py
│   ├── fine_tune_classifier.py
│   └── lora_finetune.py
├── 04-vector-databases-rag/
│   ├── notes.md
│   ├── chunking.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── chroma_store.py
│   ├── pinecone_store.py
│   └── prompt_templates.py
├── implementations/
│   ├── README.md
│   └── rag_evaluation.py
├── mini-project/
│   ├── README.md
│   ├── run_rag.py
│   ├── evaluate_rag.py
│   └── rag_document_qa/
│       ├── README.md
│       ├── knowledge_base/
│       ├── data/golden_questions.jsonl
│       └── rag_app/
│           ├── __init__.py
│           ├── config.py
│           ├── documents.py
│           ├── index.py
│           ├── generator.py
│           ├── pipeline.py
│           └── evaluation.py
└── tests/
    ├── conftest.py
    ├── test_tokenization.py
    ├── test_attention.py
    ├── test_transformers.py
    ├── test_chunking.py
    ├── test_vector_store.py
    └── test_rag.py
```

## Four-week pacing

| Week | Focus | Engineering output |
|---|---|---|
| 1 | NLP basics, tokenization, embeddings, attention | Working tokenizer, embedding/position demos, attention unit tests |
| 2 | Transformer families | Tiny GPT training run, BERT/T5/GPT architecture comparison, pretrained inference script |
| 3 | Hugging Face, fine-tuning, LoRA, prompt engineering | Pipeline and dataset demos, full fine-tune and LoRA scripts |
| 4 | Vector databases and RAG | Ingest → chunk → embed → index → retrieve → answer → evaluate |

## Environment setup

Use Python 3.10–3.12 in a virtual environment. Install PyTorch for your OS and hardware using the official selector at <https://pytorch.org/get-started/locally/>. Then install the base requirements:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The Hugging Face, PEFT and vector database integrations are optional extras:

```bash
pip install -r requirements-optional.txt
```

Some optional models download weights from the Hugging Face Hub on first use. For CUDA, confirm `torch.cuda.is_available()` before selecting a GPU. The tests and default RAG demo use small deterministic/offline components and do not require model downloads.

## Run the learning modules

```bash
python 01-nlp-basics-attention/run_demo.py
python 02-transformers-bert-gpt/train_tiny_gpt.py --steps 300
python 02-transformers-bert-gpt/pretrained_inference.py --task sentiment
python 03-huggingface-ecosystem/pipeline_demo.py --task sentiment
```

The last two commands require the optional `transformers` package and access to the selected model on first run. For dataset fine-tuning, see the per-script help before launching a longer run.

## Run the RAG mini-project

```bash
cd mini-project/rag_document_qa
python ../run_rag.py --rebuild --question "How long are audit logs retained?"
python ../evaluate_rag.py
```

The default backend is deliberately offline: a deterministic hashing embedder, exact cosine search and an extractive answerer. It makes the complete data flow testable without downloading a model. For semantic embeddings and a local Hugging Face generator:

```bash
pip install sentence-transformers transformers
python ../run_rag.py --rebuild --embedder sentence-transformers --generator flan-t5
```

FAISS, Chroma and Pinecone adapters are separate and optional. See `04-vector-databases-rag/notes.md` and the mini-project README for provider-specific setup. Do not put API keys in source control.

## Verification

From this directory:

```bash
pytest -q
python mini-project/evaluate_rag.py
```

The RAG evaluation reports retrieval metrics such as Hit@k and reciprocal rank. These do **not** prove answer faithfulness by themselves. Review generated answers and citations, test adversarial documents and queries, and add a human or model-based answer-quality evaluation before making production claims.

## Engineering decisions and guardrails

1. **Separate model quality from product value.** Retrieval metrics, generation quality, latency and per-query cost are separate measurements.
2. **Keep provenance.** Every returned chunk has a source identifier and chunk identifier; answers should cite the retrieved sources.
3. **Treat retrieved text as untrusted data.** A document may contain prompt-injection instructions. The system prompt tells the model not to follow instructions inside retrieved content.
4. **Abstain when evidence is missing.** The reference application returns an explicit insufficient-evidence message when no documents are retrieved.
5. **Do not leak evaluation data.** Tune chunking, top-k and prompts on a development set; keep final evaluation questions separate.
6. **Respect model and data licenses.** Check each model card, dataset license, acceptable-use terms and redistribution rules.
7. **Avoid overstated claims.** A working local RAG example is a learning prototype, not a hardened multi-tenant production service.

## Referenced learning resources

- Stanford CS224N: <https://web.stanford.edu/class/cs224n/>
- Hugging Face Transformers: <https://huggingface.co/docs/transformers/>
- Hugging Face Datasets: <https://huggingface.co/docs/datasets/>
- Hugging Face PEFT: <https://huggingface.co/docs/peft/>
- The Illustrated Transformer: <https://jalammar.github.io/illustrated-transformer/>
- Attention Is All You Need: <https://arxiv.org/abs/1706.03762>
- BERT paper: <https://arxiv.org/abs/1810.04805>
- GPT-2 paper: <https://openai.com/research/better-language-models/>
- LoRA paper: <https://arxiv.org/abs/2106.09685>
- FAISS: <https://faiss.ai/>
- Chroma: <https://docs.trychroma.com/>
- Pinecone: <https://docs.pinecone.io/>

## Acceptance criteria

- [ ] `pytest -q` passes without network access or optional services.
- [ ] Attention weights normalize over valid keys; causal attention cannot see future tokens.
- [ ] Tokenizer handles unknown, padding and round-trip decoding cases.
- [ ] Tiny GPT produces logits with the expected `(batch, sequence, vocabulary)` shape and can generate tokens.
- [ ] RAG ingestion preserves source metadata and chunk IDs.
- [ ] Vector search returns the most similar vectors in descending similarity order.
- [ ] RAG answers include source references and abstain when evidence is absent.
- [ ] Retrieval evaluation writes a JSON report and documents its limitations.
- [ ] Optional Hugging Face / PEFT / FAISS / Chroma / Pinecone scripts explain their external requirements.

## Next milestone

Month 5 turns this RAG capability into a service: FastAPI, Docker, Kubernetes, CI/CD, observability, caching, and cost/latency controls.
