# Five-Minute Capstone Demo Script

1. **Problem (30 sec):** A SaaS support team repeats answers from policy documents and needs reliable first responses with provenance.
2. **Architecture (45 sec):** Show the Month 4 RAG retriever, the Month 6 orchestrator, the generator fallback, allowlisted tools and observability.
3. **Grounded question (60 sec):** Ask “How long are audit events retained?” Show answer and source file citation.
4. **Abstention (30 sec):** Ask about a policy not present in the knowledge base. Show the assistant refusing to invent an answer.
5. **Read-only tool (30 sec):** Ask “Is the service operational?” Show the static demo status tool and its provenance.
6. **Human approval (60 sec):** Request a support ticket. Show pending action, approve as same principal, then show ticket ID. Attempt cross-tenant approval in tests, not with private data.
7. **Evaluation and limits (45 sec):** Run pytest and evaluation report. Explain small smoke-test set, synthetic data and demo identity limitations.
8. **Next step (20 sec):** Explain production upgrades: verified OIDC, durable action store, tenant-filtered vector index, tracing and staged eval gates.
