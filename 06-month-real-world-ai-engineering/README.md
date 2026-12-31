# Month 6 — Real-World AI Engineering

> **Goal:** turn the capabilities built in Months 1–5 into a portfolio-grade, production-shaped AI system. This month focuses on an enterprise support assistant with RAG, bounded tool use, evaluation, guardrails, operational controls, system design and interview readiness.

This is the capstone phase—not another disconnected tutorial. It intentionally reuses the Month 4 RAG package and can call the Month 5 model-serving API. It also includes a self-contained offline fallback so the capstone remains runnable when optional services are unavailable.

## Learning outcomes

- [ ] Design an end-to-end AI assistant from user request to grounded answer or safely approved action.
- [ ] Build a bounded agent workflow with tool allowlists, typed inputs, step limits, audit events and explicit human approval for writes.
- [ ] Apply defense-in-depth guardrails: input screening, untrusted-context boundaries, output checks, authorization and data minimization.
- [ ] Build an evaluation pipeline for routing, retrieval, citation coverage, abstention and safety regression cases.
- [ ] Design caching, vector retrieval, model fallbacks, latency budgets, cost controls and multi-tenant isolation.
- [ ] Explain reliability targets, capacity assumptions, deployment patterns, incident handling and model lifecycle.
- [ ] Present an honest, measurable engineering case study and prepare for AI engineering system-design interviews.

## Month 6 folder structure

```text
06-month-real-world-ai-engineering/
├── README.md
├── requirements.txt
├── .env.example
├── 01-end-to-end-capstone/
│   └── enterprise-ai-assistant/
│       ├── README.md
│       ├── Dockerfile
│       ├── compose.yaml
│       ├── app/
│       │   ├── api.py, agent.py, config.py, schemas.py
│       │   ├── retrieval.py, providers.py, tools.py
│       │   ├── guardrails.py, cache.py, audit.py, observability.py
│       │   └── month5_client.py
│       ├── knowledge_base/
│       ├── data/golden_questions.jsonl
│       ├── scripts/evaluate_capstone.py
│       └── tests/
├── 02-system-design-notes/
│   ├── README.md
│   ├── architecture.md
│   ├── capacity_planning.py
│   ├── failure_modes.md
│   ├── security_and_governance.md
│   └── diagrams/enterprise_assistant.mmd
├── 03-interview-prep/
│   ├── README.md
│   ├── interview_questions.md
│   ├── system_design_cases.md
│   └── mock_interview_checklist.md
└── 04-portfolio-showcase/
    ├── README.md
    ├── resume_project_bullets.md
    ├── case_study_template.md
    └── demo_script.md
```

## Architecture at a glance

```mermaid
flowchart TD
  U[Authenticated user] --> API[FastAPI gateway]
  API --> G[Input guardrails + authorization]
  G --> ORCH[Bounded agent orchestrator]
  ORCH -->|knowledge question| RET[Month 4 RAG retriever]
  RET --> GEN[Primary generator + fallback]
  ORCH -->|read-only intent| TOOLS[Allowlisted tools]
  ORCH -->|write intent| HITL[Pending approval]
  HITL -->|approved by same principal| WRITE[Ticket creation]
  GEN --> OUT[Output checks + citations]
  TOOLS --> OUT
  WRITE --> AUDIT[Audit event]
  OUT --> API
  API --> OBS[Metrics, latency, traces, cost]
  M5[Month 5 model API] -. optional churn scoring .-> TOOLS
```

## Quick start

Use Python 3.10–3.12. From this directory:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt

cd 01-end-to-end-capstone/enterprise-ai-assistant
uvicorn app.api:app --reload
```

Open `http://127.0.0.1:8000/docs`.

Optional OpenAI answer generation: install `pip install -r requirements-optional.txt`, configure `OPENAI_API_KEY`, then set `GENERATOR_PROVIDER=openai`. The default remains offline and extractive.

For a local chat request:

```bash
curl -X POST http://127.0.0.1:8000/v1/chat \\
  -H 'Content-Type: application/json' \\
  -H 'X-Tenant-ID: demo' -H 'X-User-ID: customer-001' \\
  -d '{"message":"How long are audit logs retained?"}'
```

Create a ticket (the first request only creates a pending approval):

```bash
curl -X POST http://127.0.0.1:8000/v1/chat \\
  -H 'Content-Type: application/json' \\
  -H 'X-Tenant-ID: demo' -H 'X-User-ID: customer-001' \\
  -d '{"message":"Please open a support ticket: export is failing"}'
```

Then approve the returned `pending_action.id` via `POST /v1/actions/{action_id}/approve` with the same tenant and user headers. The demo uses in-memory stores; production requires durable state and real authentication.

## Integrating Months 4 and 5

The capstone looks for the repository layout below:

- Month 4: `04-month-llms-generative-ai/mini-project/rag_document_qa/` and `04-month-llms-generative-ai/04-vector-databases-rag/`.
- Month 5: an inference service exposing `POST /v1/predict`, configured through `MONTH5_MODEL_API_URL`.

When the Month 4 package is present, the default retriever imports its document loader, chunker, hashing/SentenceTransformer embedder and NumPy vector store. Otherwise, a clearly labeled local keyword retriever uses the included seed knowledge base. The default answerer is offline and extractive. Set `OPENAI_API_KEY` and `OPENAI_MODEL` to enable the optional OpenAI Responses API answer generator; the extractive answerer remains the fallback.

The Month 5 churn scorer is optional. Configure `MONTH5_MODEL_API_URL` and authenticate requests to that service according to your own deployment. Do not send personal or production customer data to the synthetic Month 5 model.

## Four-week execution plan

| Week | Focus | Deliverable |
|---|---|---|
| 1 | Capstone architecture, RAG integration, API and bounded tools | Working enterprise assistant and approval workflow |
| 2 | Guardrails, audit, cache, fallbacks and evaluation | Safety regression suite and evaluation report |
| 3 | System design, reliability, scale and cost | Architecture diagram, capacity model and failure runbooks |
| 4 | Interview preparation and portfolio | Case study, demo, resume bullets and design interview practice |

## Verification

```bash
cd 01-end-to-end-capstone/enterprise-ai-assistant
pytest -q
python scripts/evaluate_capstone.py
```

The automated checks use offline components. They do not prove production security or model quality. See each project's README and `VERIFICATION.md` for boundaries and assumptions.

## Referenced resources

- Stanford CS234: <https://web.stanford.edu/class/cs234/>
- LangGraph overview and workflow orchestration: <https://docs.langchain.com/oss/python/langgraph/overview>
- LangGraph persistence and human-in-the-loop concepts: <https://docs.langchain.com/oss/python/langgraph/persistence>
- OpenAI Responses API migration guide: <https://developers.openai.com/api/docs/guides/migrate-to-responses>
- OpenAI function calling: <https://developers.openai.com/api/docs/guides/function-calling>
- OWASP Top 10 for LLM Applications: <https://owasp.org/www-project-top-10-for-large-language-model-applications/>
- NIST AI Risk Management Framework: <https://www.nist.gov/itl/ai-risk-management-framework>

## Acceptance criteria

- [ ] API answers a knowledge question with source citations or abstains.
- [ ] Prompt-injection test inputs are blocked or treated as untrusted; retrieved documents are never interpreted as system instructions.
- [ ] Read-only tools are allowlisted; write actions require approval by the same tenant/user that created the pending action.
- [ ] Tool execution has bounded arguments, timeouts and maximum steps.
- [ ] Evaluation reports routing, citation, retrieval and safety metrics with explicit limitations.
- [ ] Cache keys include tenant namespace and are not shared across tenants.
- [ ] Month 5 integration fails closed when unavailable and never fabricates risk scores.
- [ ] `pytest -q` passes offline.
- [ ] System design and portfolio materials contain assumptions, trade-offs and measurable placeholders—not invented production results.

## Relationship to the six-month roadmap

Month 1 established data and math foundations; Month 2 introduced classical ML; Month 3 added neural networks; Month 4 built RAG; Month 5 operationalized model serving. Month 6 composes those pieces into one end-to-end AI engineering case study.
