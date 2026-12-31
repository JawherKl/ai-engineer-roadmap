# Failure Modes and Operational Runbook

| Failure | User impact | Detection | Safe response | Recovery |
|---|---|---|---|---|
| Vector database unavailable | No evidence retrieval | dependency health, retrieval error rate | abstain; use only ACL-safe valid cache | restore DB, validate index manifest, replay retrieval eval |
| Embedding model mismatch | Irrelevant retrieval | index manifest dimension/model check | fail readiness; do not query incompatible vectors | rebuild versioned index and compare eval |
| LLM provider timeout | Delayed/no answer | timeout and provider error metrics | extractive fallback or abstain | bounded retry with backoff; circuit breaker |
| Prompt injection in document | unsafe model behavior | red-team tests, source review | treat as untrusted content; do not execute instructions | quarantine source, sanitize/re-index, add regression case |
| Tool call arguments invalid | failed or unsafe action | validation error/audit | reject without side effect | correct caller/schema and retry safely |
| Unauthorized ticket approval | unauthorized write | approval denial audit | HTTP 403; no ticket mutation | investigate identity/session; rotate credentials if needed |
| Duplicate approval/retry | duplicate ticket | idempotency conflict | return existing action result | reconcile audit trail; enforce DB uniqueness |
| Month 5 service unavailable | no churn score | dependency error/timeout | report unavailable, never fabricate | verify model readiness and contract |
| Tenant cache leakage | data exposure | access tests, cache namespace audit | disable cache and block response | purge cache, investigate, add ACL-bound key |
| Model/prompt regression | lower quality or unsafe answer | golden eval, canary metrics | stop rollout/rollback | compare model, prompt, index and retrieval versions |

## Incident checklist

1. Identify request IDs, tenant scope and affected model/index/prompt versions.
2. Preserve redacted logs and traces; do not copy sensitive prompts into public tickets.
3. Disable the affected tool/provider or route if safety is uncertain.
4. Fall back to read-only/manual support or abstain.
5. Roll back the compatible app + prompt + model + index tuple.
6. Add the failure to the evaluation set and verify the fix in staging.
7. Record root cause, detection gap, customer impact, corrective action and owner.
