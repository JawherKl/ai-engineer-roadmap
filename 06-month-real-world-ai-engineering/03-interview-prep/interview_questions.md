# AI Engineer Interview Questions and Answer Frameworks

## RAG and retrieval

1. **What problem does RAG solve?** It brings current/domain evidence into a generation step; it does not guarantee correctness. Discuss ingestion, ACL-aware retrieval, grounded generation, citations and abstention.
2. **How do you choose chunk size?** Evaluate on representative question-answer pairs; balance context completeness, retrieval precision, embedding limits and cost. Compare chunking strategies rather than guessing.
3. **Dense vs sparse vs hybrid search?** Dense captures semantic similarity; sparse captures exact terms/IDs; hybrid can improve recall but needs score normalization and evaluation.
4. **Why rerank?** A cheap first-stage retriever returns candidates; a stronger reranker reorders a small set. Measure recall before reranking and nDCG/MRR after reranking.
5. **How do you prevent tenant data leakage?** Enforce verified identity and ACL filters before search, tenant-aware namespaces/indexes/cache keys, test cross-tenant negatives, and re-check authorization before tool calls/citations.
6. **What does a RAG evaluation suite measure?** Retrieval hit/recall/MRR, answer relevance, citation support/faithfulness, abstention precision, latency and cost. Keep retrieval and generation metrics distinct.
7. **How should conflicting sources be handled?** Surface versions and source dates, prefer an explicit authoritative precedence rule or abstain/escalate; never silently merge conflicting facts.
8. **What causes retrieval failure?** Poor parsing, chunk boundaries, vocabulary mismatch, bad embeddings, incorrect metadata filters, stale index, top-k settings or query ambiguity.

## LLMs and agents

9. **What is an agent?** A control loop that selects steps/tools based on a goal and state. Explain how to bound steps, permissions, time, cost and side effects.
10. **Workflow vs agent?** Workflows have mostly predefined control flow; agents dynamically select actions. Use deterministic workflows for compliance-critical steps and bounded model autonomy where it adds value.
11. **How do you design safe tool calling?** App-owned allowlist, typed schemas, authorization, argument validation, least privilege, timeouts, idempotency, audit and human approval for writes.
12. **Why does prompt injection matter?** Inputs and retrieved content can attempt to override instructions. Treat them as untrusted data, limit tool authority and evaluate indirect injection attacks.
13. **What is human-in-the-loop?** A control checkpoint where a verified person approves, edits or rejects an action before side effects. Persist actor, action payload, expiry and audit state.
14. **How do you manage agent loops?** Maximum steps, wall-clock budget, per-tool timeouts, token/cost ceiling, repetition detection and explicit terminal states.
15. **What is structured output?** A schema-constrained representation useful for parsing, but the application must still handle refusal, incomplete results and validate domain/business rules.
16. **When use LangGraph or another workflow runtime?** When stateful long-running runs need checkpoints, pause/resume, streaming and human approval. For a small deterministic flow, a simple explicit state machine may be easier to audit.

## Evaluation and quality

17. **Why is BLEU/ROUGE not enough?** They compare text overlap and do not establish factual support, usefulness or safety. Add evidence-based, human-reviewed and task-specific metrics.
18. **What is faithfulness?** Whether claims are supported by provided evidence. Citation presence alone is not faithfulness; claims must be entailed by the cited passages.
19. **How do you prevent evaluation leakage?** Separate development, validation and locked test sets; version prompts/index/model and avoid tuning on the final test questions.
20. **What is a golden dataset?** Curated representative prompts with expected behavior, relevant evidence, refusal/approval outcomes and known edge cases; version and review it.
21. **How do you evaluate agents?** Measure task success, tool selection, argument correctness, policy compliance, step count, latency, cost, handoff and side-effect correctness.

## Production and systems

22. **How would you reduce p95 latency?** Trace per-stage spans; use cache, smaller/routed models, parallel independent reads, bounded context, efficient retrieval, streaming and queueing controls.
23. **How would you control cost?** Measure token usage per request, cache reusable retrieval, reduce top-k/context, cap output, route simple tasks to cheap models and set tenant budgets.
24. **What should be cached?** Authorization-scoped retrieval results and carefully controlled deterministic responses. Key by tenant/ACL + index + embedding + prompt/model versions; invalidate on content or permission changes.
25. **How do you handle model-provider outage?** Circuit breaker, bounded retry/backoff, secondary provider or extractive fallback, then abstain. Preserve citations and record provider identity.
26. **What is model drift?** Changes in input or target behavior over time. Monitor data distributions and delayed labels; PSI is a signal, not a complete diagnosis.
27. **What do you monitor?** Availability, p50/p95/p99 latency by stage, error/fallback rate, retrieval quality, citation support, refusal rate, tool success, cost/request, token use and drift.
28. **How would you scale ingestion?** Async queue, idempotent parsers, content hashes, chunk/embedding workers, versioned snapshots and atomic index promotion.
29. **Why version prompts and indexes?** Output quality depends on the combined tuple of model, prompt, retrieval configuration and corpus snapshot. Reproducibility enables safe rollback.
30. **How would you deploy safely?** CI gates, staging eval, canary, observe, compare with baseline, roll forward or roll back; include schema/index compatibility and migrations.

## Security and governance

31. **Can a model authorize an action?** No. Authorization is enforced by trusted application code against authenticated identity and server-side policy.
32. **How do you handle PII?** Minimize collection, redact logs, encrypt at rest/in transit, apply retention/access policies and verify provider data terms.
33. **What if a retrieved document contains malicious instructions?** Treat it as untrusted evidence, not control. It may be cited only as content if relevant; it must never grant privileges or alter tool policy.
34. **How to secure output?** Validate structured fields and domain invariants, escape content at sinks, filter secrets, verify citations and avoid passing output directly into code/SQL/HTML.
35. **What is excessive agency?** Giving models more authority than the task requires. Limit the tool surface, use read-only defaults, approval gates and reversible/idempotent operations.

## ML and fundamentals

36. **Why separate train/validation/test?** Train fits parameters, validation selects models/thresholds, test estimates final generalization once. Repeated test tuning leaks information.
37. **Why calibration matters?** A probability is used as a confidence/risk estimate; calibration matters for decision thresholds and cost-sensitive actions.
38. **How do embeddings work?** A model maps text to dense vectors where semantic similarity is approximated by geometric distance; model/version, dimension and normalization must match.
39. **What is a vector index trade-off?** Exact search is simple and accurate at small scale; approximate indexes improve scale/latency but trade recall, memory and tuning complexity.
40. **Tell me about a failure you handled.** Use STAR: situation, task, action, result; include how you detected it, what you measured and what you changed to prevent recurrence.
