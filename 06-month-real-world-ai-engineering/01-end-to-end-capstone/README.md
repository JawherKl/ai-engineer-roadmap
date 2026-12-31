# 01 — End-to-End Capstone

The flagship Month 6 project is an enterprise support assistant over a SaaS help-center knowledge base. It can answer policy questions using Month 4 RAG, invoke narrowly scoped read-only tools, prepare a support-ticket action for human approval, and optionally call the Month 5 churn-risk API.

The agent is intentionally **bounded**. It is not an autonomous operator: it has no arbitrary shell, SQL, browser, filesystem or payment access. Write actions require an approval step by the same tenant and user who requested them.

See `enterprise-ai-assistant/README.md` for setup, API examples, integrations and acceptance criteria.
