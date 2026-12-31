# Resume / LinkedIn Project Bullets

Use only bullets you can demonstrate in the repository and explain in an interview. Adapt the technology list to exactly what you actually ran.

## Safe, implementation-based draft

- Built an end-to-end enterprise support assistant combining retrieval-augmented generation, source citations, bounded tool execution and human approval for write actions.
- Integrated a prior RAG implementation through a retriever adapter and added an offline fallback path to keep local development and tests reproducible.
- Implemented tenant-scoped retrieval caching, tool allowlists, typed request validation, guardrail checks, request correlation and structured audit events.
- Added a golden-question evaluation runner covering intent routing, expected-source retrieval, citation presence and safety regression scenarios.
- Documented production architecture trade-offs for vector search, model fallback, latency/cost budgets, data isolation, monitoring and rollback.

## Optional quantified bullets — fill only after measuring

- Reduced [baseline] to [measured result] on [N] representative questions using [cache/retrieval/model change], measured on [hardware/date/test harness].
- Achieved [measured] retrieval Recall@k and [human-reviewed] citation support on a held-out evaluation set of [N] questions.
- Served [measured RPS] at [p95 latency] with [error rate] on [instance type / deployment], using [load test and duration].

## Suggested project entry

**Enterprise AI Support Assistant | Python, FastAPI, RAG, Vector Search, LLMs, Guardrails, Evaluation**

[GitHub repository link] · [Demo link, if deployed] · [Architecture diagram]
