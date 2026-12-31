# Enterprise AI Assistant — RAG + Bounded Tools

## Business problem

A SaaS support organization handles repeated questions about billing, security, exports, permissions and service commitments. The assistant should shorten policy lookup time and standardize first responses while preserving source provenance and escalating actions that change state.

## Main capabilities

1. **Knowledge answers:** Month 4 RAG retriever, source IDs, extractive offline answerer, optional OpenAI Responses API generation and fallback.
2. **Bounded agent workflow:** intent routing, allowlisted read-only tools, maximum steps and explicit action records.
3. **Human approval:** a support ticket is prepared as a pending action. Only the same tenant/user can approve it.
4. **Guardrails:** heuristic injection screening, PII redaction for audit logs, evidence boundaries, output validation, tool authorization and abstention.
5. **Evaluation:** golden questions and behavioral cases measure routing, evidence retrieval, citation inclusion and safety outcomes.
6. **Operations:** request IDs, latency and route counters, bounded cache with tenant-aware keys, readiness information and model fallback.

## Quick start

Run from this folder:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r ../../requirements.txt
uvicorn app.api:app --reload
```

API docs: `http://127.0.0.1:8000/docs`.

## API contract

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health/live` | Process liveness |
| GET | `/health/ready` | Dependency readiness summary |
| GET | `/metrics` | Small Prometheus-compatible metric exposition |
| POST | `/v1/chat` | Ask a question or request an agent action |
| POST | `/v1/actions/{action_id}/approve` | Approve a pending ticket action |
| GET | `/v1/model` | Active generator/retriever metadata |

Every request should provide `X-Tenant-ID` and `X-User-ID`. These headers are only demo identity fields, **not authentication**. A real deployment must derive principal identity from a verified JWT/OIDC session or API gateway, then enforce tenant, role and document-level permissions server-side.

## Example: knowledge question

```bash
curl -X POST http://127.0.0.1:8000/v1/chat \
  -H 'Content-Type: application/json' \
  -H 'X-Tenant-ID: demo' -H 'X-User-ID: customer-001' \
  -d '{"message":"How long are audit logs retained?"}'
```

## Example: human-approved write

```bash
curl -X POST http://127.0.0.1:8000/v1/chat \
  -H 'Content-Type: application/json' \
  -H 'X-Tenant-ID: demo' -H 'X-User-ID: customer-001' \
  -d '{"message":"Please open a support ticket: CSV export is failing"}'
```

The response includes `pending_action.id`; the ticket is **not** created yet. Approve it:

```bash
curl -X POST http://127.0.0.1:8000/v1/actions/ACTION_ID/approve \
  -H 'X-Tenant-ID: demo' -H 'X-User-ID: customer-001'
```

An action created by another user or tenant cannot be approved by this principal.

## Month 4 and Month 5 integration

### Month 4 RAG

Default integration path: `../../../../04-month-llms-generative-ai/mini-project/rag_document_qa/` and `../../../../04-month-llms-generative-ai/04-vector-databases-rag/` relative to repository root. Override `MONTH4_ROOT` with the Month 4 folder path if your layout differs.

When detected, the adapter reuses Month 4 document loader, chunker, embedder, NumPy vector store and RAG pipeline. If not detected, the app uses its local keyword retriever over `knowledge_base/`. The fallback is lexical retrieval, not semantic embedding search.

### Month 5 model API

Set `MONTH5_MODEL_API_URL`, e.g. `http://localhost:8001`, to the Month 5 service base URL. The `Month5ModelClient` calls `POST /v1/predict` with validated named features. The capstone does not invent a score when that service is unavailable. The churn-risk route is only a demonstration using synthetic example feature rows and should not be wired to real customer identity without authorization, privacy review and a proper feature service.

## Optional OpenAI Responses API generation

Install the optional SDK (`pip install -r ../../requirements-optional.txt`) and configure the environment:

```bash
pip install openai
export OPENAI_API_KEY='...'
export OPENAI_MODEL='gpt-5-mini'
export GENERATOR_PROVIDER='openai'
```

The provider sends only the current question and retrieved passages to the model. Retrieved content is explicitly marked as untrusted evidence. On provider error, the app falls back to the offline extractive answerer. Review model availability, data processing terms, region, retention settings, pricing and usage limits before sending any real business content.

## Docker

```bash
docker build -t enterprise-ai-assistant:local .
docker run --rm -p 8000:8000 \
  -e DEFAULT_TENANT_ID=demo \
  enterprise-ai-assistant:local
```

The image is a local learning artifact. Production requires TLS, real authentication, secret management, network policy, persistent action/audit storage, backup/restore, vulnerability scanning and a reviewed release process.

## Evaluation

```bash
python scripts/evaluate_capstone.py
pytest -q
```

Evaluation output: `outputs/capstone_evaluation.json`. The built-in set is small and hand-authored; use it to prevent regressions, not to claim production quality.

## Important production gaps

- In-memory action store, ticket store, retrieval cache and observability counters reset on restart; use durable database/Redis and shared telemetry collectors.
- The demo knowledge corpus is shared/public. Multi-tenant private documents require tenant-scoped indexes or mandatory metadata filters before retrieval, plus ACL-aware citations.
- Regex input/output guardrails are only defense-in-depth heuristics. They do not replace model policies, content moderation, sandboxing, least privilege, security testing or human review.
- Use a workflow engine/checkpointer such as LangGraph when runs need durable state, resumability, long-lived approvals, event streaming or human-in-the-loop pauses.
- Implement idempotency keys, action expiry, approval audit, retries with backoff and compensating actions before real write tools are connected.
