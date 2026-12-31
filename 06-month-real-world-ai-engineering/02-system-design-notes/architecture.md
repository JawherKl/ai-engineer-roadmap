# Enterprise AI Assistant — System Design

## 1. Requirements

### Functional
- Answer policy questions from approved documents with source citations.
- Abstain when evidence is missing or retrieval confidence is below a tuned threshold.
- Call a small allowlist of read-only tools.
- Prepare side-effecting actions and require an authorized human to approve them.
- Capture request IDs, tool/audit events, latency, provider fallback and evaluation results.

### Non-functional (starting targets, not measured claims)
- Availability target: 99.9% monthly for the user-facing API after production hardening.
- Latency budget: p95 under 3 seconds for cached/local answers; provider generation may require a larger separate budget.
- Safety: no side-effecting action without authorization, validation, idempotency and approval.
- Data isolation: tenant identity is verified before retrieval; tenant ACL is applied before ranking and before citation.
- Recoverability: action and conversation state is durable, backed up and replayable within defined RPO/RTO.

Targets must be validated with realistic workloads and customer requirements before being committed as SLOs.

## 2. Logical architecture

1. API gateway authenticates the principal and enforces request size/rate limits.
2. Orchestrator validates input, selects a deterministic workflow and sets a step/time budget.
3. Retrieval layer applies tenant/document ACL filters, retrieves top-k passages and returns provenance.
4. Generator receives only selected context, uses a primary provider and a bounded fallback, then is checked for output shape and citations.
5. Tool layer provides typed, allowlisted capabilities; read-only calls are separate from writes.
6. Human approval service stores pending action, actor, tenant, expiry, idempotency key and audit state.
7. Observability correlates logs, traces, metrics, evaluations and model/provider versions.

## 3. Agent control flow

Prefer deterministic workflow nodes for mandatory controls. The LLM may summarize or propose a tool intent, but the application—not the model—validates the tool name, arguments, permissions, budget and approval. A practical state machine is:

`RECEIVE → AUTHENTICATE → INPUT_GUARD → ROUTE → RETRIEVE/TOOL → GENERATE → OUTPUT_GUARD → RESPOND`.

Write tools branch to `PENDING_APPROVAL → HUMAN_REVIEW → IDEMPOTENT_EXECUTION`; rejected or expired actions terminate without execution. Cap loops with `MAX_AGENT_STEPS`, tool timeouts and a global wall-clock deadline.

For long-running workflows, resumable approvals, persistent checkpoints and streaming, consider a graph runtime such as LangGraph rather than extending an ad hoc in-memory loop. Its docs describe state graphs, durable execution and human-in-the-loop controls: <https://docs.langchain.com/oss/python/langgraph/overview>.

## 4. RAG and search

- Ingestion: normalize, classify, version and hash documents; reject unsupported file types and scan uploads.
- Chunking: keep sections and semantic boundaries; test chunk sizes/overlap against golden questions.
- Embeddings: track model name/version, normalization and dimensions in an index manifest.
- Retrieval: apply mandatory ACL/tenant filtering before top-k; add hybrid sparse+dense search and reranking only when evaluation justifies the cost.
- Generation: include only top evidence, source IDs and strict no-evidence behavior.
- Citations: validate that cited source IDs exist in the retrieved set; measure entailment/support separately.
- Refresh: incremental re-index with versioned snapshots and rollback; never mutate a production index in place without a recovery path.

## 5. Caching

Cache only values whose authorization scope is explicit. Key format should include tenant, role/ACL fingerprint, normalized query, index version, embedding model version, generator/model version and prompt version. Avoid caching user-private context under a global key. Use TTL, size limits, invalidation after document updates and separate caches for retrieval and final answers. The Month 6 demo caches retrieval only using tenant + shared-public-corpus namespace.

## 6. Latency budget example

| Stage | Example p95 budget |
|---|---:|
| Gateway/auth + validation | 100 ms |
| Query embedding | 120 ms |
| Vector retrieval | 150 ms |
| Optional reranking | 250 ms |
| LLM generation | 1,900 ms |
| Output validation + serialization | 100 ms |
| Total | 2,620 ms |

These are allocation assumptions for design practice, not observed benchmark results. Track each span, not only end-to-end latency. A timeout at one stage should trigger a documented fallback or graceful failure—not unbounded retries.

## 7. Cost model

Estimate monthly cost as:

`C_total = C_embedding + C_generation + C_vector_store + C_compute + C_observability + C_data_transfer`.

For token-priced generation:

`C_generation = (input_tokens / 1,000,000 × input_rate) + (output_tokens / 1,000,000 × output_rate)`.

Measure per request and per resolved case. Control cost with context truncation, retrieval top-k, caching, model routing, output limits, batch embedding and request quotas. Use provider-reported usage and current contract rates; never treat the demo character-based estimate as a bill.

## 8. Reliability and fallback

- Primary generator failure → extractive/evidence-only fallback or abstain.
- Vector store unavailable → serve only if a valid cached result is authorization-safe; otherwise report degraded state.
- Month 5 model API unavailable → no risk prediction; return unavailable state.
- Tool timeout → return a retry-safe error and record correlation ID.
- Write-action duplicate → idempotency key returns existing result; no duplicate ticket.
- Conflicting documents → surface conflict and request human review.

## 9. Scaling strategy

Start with one stateless API deployment and externalize state. Scale inference workers separately from retrievers and background ingestion workers. Put durable conversations/actions/audit in managed stores. Use a shared cache, vector database with namespaces or ACL filters, queue-based ingestion, model gateway and rate-limited provider connections. Horizontal scale requires stateless API instances and shared storage; in-memory state is not sufficient.

## 10. Deployment and release

Promote immutable image/model/index versions through development → staging → production. Run unit, integration, prompt-injection, access-control and golden-eval gates before deployment. Canary a new prompt/model/index version; monitor quality, refusal rate, retrieval hit rate, p95 latency, provider error/fallback rate and cost per answer. Roll back the whole compatible tuple (app, prompt, model, index manifest) when regressions exceed thresholds.
