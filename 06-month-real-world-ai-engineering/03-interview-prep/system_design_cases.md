# System Design Practice Cases

## Case 1 — Enterprise knowledge assistant for 50,000 users

**Clarify:** tenant count, docs per tenant, QPS, languages, freshness, permissions, retention, target p95, model/provider constraints and supported actions.

**Design:** API gateway/OIDC → policy layer → orchestrator → ACL-filtered hybrid retrieval → reranker → LLM gateway → citation/output validation → response. Ingestion is a separate queue-driven pipeline. State, cache, audit and indexes are tenant-aware.

**Discuss:** request sizing, token/cost budget, p95 spans, cache isolation, index refresh, model fallback, rate limits, canary and eval. Identify which operations are read-only and which require a human approval.

## Case 2 — Support agent that can create tickets

Use an explicit action proposal object. The user sees the issue summary, priority, target workspace and effect. A verified support user approves. The system checks tenant, role, expiry and action hash again; writes with an idempotency key; emits audit event; and returns ticket ID. Retry returns the original ticket rather than creating a duplicate.

## Case 3 — RAG quality regresses after a model change

Freeze rollout, compare model/prompt/index versions, inspect retrieval and generation spans, run golden queries by category, analyze chunk/source changes, test rollback tuple. Avoid changing chunking, embedding model, generator and prompt simultaneously; isolate variables.

## Case 4 — Provider outage and latency spike

Circuit-break provider after bounded failures; serve safe cached or extractive answer if evidence exists, otherwise abstain. Do not retry synchronously without limit. Shed low-priority traffic, cap concurrency, expose degraded readiness and alert on p95/fallback/cost. Restore gradually and run quality checks.

## Case 5 — Multi-tenant data isolation

Identity verified at gateway. Resolve tenant + ACL server-side. Use tenant namespace or mandatory metadata filter on every retrieval. Include ACL fingerprint in cache key. Authorize citations and tools independently. Test a tenant-A query with tenant-B-only document and require zero retrieval. Review backups, logs, traces and evaluation artifacts for leakage too.

## Interview answer structure

1. Ask clarifying questions and define SLOs.
2. Estimate volume, tokens, concurrency and storage.
3. Draw data plane and control plane.
4. Walk one request and one ingestion event.
5. Cover access control, failure, observability and rollback.
6. Name trade-offs, assumptions and what you would measure first.
