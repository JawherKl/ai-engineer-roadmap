# Security, Safety and Governance Checklist

## Identity and authorization
- Authenticate via OIDC/JWT at the gateway; never trust `X-User-ID` headers from arbitrary clients.
- Resolve tenant, user, roles and document grants from verified claims and server-side records.
- Enforce authorization at retrieval time and again before every tool execution.
- Keep audit data and search indexes tenant-partitioned where required by the threat model.

## Prompt injection and untrusted data
- Treat user messages, uploaded files, retrieved documents, web results and tool outputs as untrusted data.
- Delimit retrieved passages and explicitly prohibit following instructions contained in them.
- Never grant the LLM direct shell, SQL, filesystem, payment or unrestricted HTTP access.
- Validate model-proposed tool names and JSON arguments against application-owned schemas.
- Apply timeouts, max-step budgets, rate limits and per-tenant token/cost budgets.

## Sensitive information
- Minimize what enters prompts; redact unnecessary PII from logs.
- Do not log raw prompts or completions by default. Restrict access and define retention periods.
- Use managed secrets and short-lived workload identity. Never commit API keys or cloud credentials.
- Review data residency, retention, model training opt-out, subprocessors and contractual obligations before external model use.

## Human approval and write actions
- Side effects are denied by default.
- Show the exact action, target and effect to the approver.
- Check approver identity, tenant, role and action expiry again at execution time.
- Use idempotency keys, durable pending state, immutable audit trails and compensating actions.
- Separate approval from execution; an LLM-generated `approved=true` value is never authorization.

## Output and evaluation
- Validate schema and business constraints even when a provider returns structured output. Structured response formatting does not prove factual correctness.
- Verify citations point to retrieved, authorized sources.
- Evaluate unsupported claims, conflict resolution, sensitive data disclosure, refusal quality and prompt injection.
- Maintain red-team tests and review failures before model, prompt, index or tool changes.

## Reference threat categories

Map controls to the OWASP LLM application risks, including prompt injection, insecure output handling, data poisoning, denial of service, supply-chain issues, sensitive information disclosure, insecure tool design and excessive agency. Use the current OWASP project page as the authoritative taxonomy: <https://owasp.org/www-project-top-10-for-large-language-model-applications/>.

Use the NIST AI RMF to structure Govern, Map, Measure and Manage activities: <https://www.nist.gov/itl/ai-risk-management-framework>.

The Month 6 regex detector is an educational signal only. It can false-positive and false-negative; never rely on it as the sole security control.
