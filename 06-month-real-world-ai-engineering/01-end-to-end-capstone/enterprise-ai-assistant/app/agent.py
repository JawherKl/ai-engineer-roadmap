from __future__ import annotations
import re, time, uuid
from .cache import TTLCache
from .guardrails import inspect_user_input, validate_answer
from .tools import Principal, ToolRegistry
from .observability import OBSERVABILITY
from .audit import audit_event

TICKET_PATTERNS = ("open a support ticket", "create a support ticket", "raise a ticket", "open ticket")
STATUS_PATTERNS = ("service status", "is the service operational", "platform status")
ACCOUNT_PATTERNS = ("my account", "account overview", "what plan am i on")
CHURN_PATTERNS = ("churn risk", "retention risk", "risk of leaving")

class EnterpriseAgent:
    def __init__(self, retriever, answerer, tools: ToolRegistry | None = None,
                 cache: TTLCache | None = None, max_steps: int = 4, top_k: int = 4):
        self.retriever, self.answerer = retriever, answerer
        self.tools = tools or ToolRegistry()
        self.cache = cache or TTLCache()
        self.max_steps = max(1, min(max_steps, 8))
        self.top_k = max(1, min(top_k, 10))

    def chat(self, message: str, principal: Principal, request_id: str | None = None) -> dict:
        request_id = request_id or str(uuid.uuid4())
        started = time.perf_counter()
        decision = inspect_user_input(message)
        if not decision.allowed:
            audit_event("guardrail_block", tenant_id=principal.tenant_id, user_id=principal.user_id,
                        request_id=request_id, outcome="blocked", details={"category": decision.category})
            return self._result("I cannot follow requests that attempt to override system or safety instructions.",
                                "guardrail_block", [], request_id, started, "none", {"reason": decision.category})

        normalized = " ".join(message.lower().split())
        steps = 0
        # Write intent: prepare but do not execute until a separate approval request.
        if any(p in normalized for p in TICKET_PATTERNS):
            steps += 1
            desc = re.sub(r"(?i).*?(?:open a support ticket|create a support ticket|raise a ticket|open ticket)\s*[:\-]?", "", message).strip()
            if not desc:
                desc = "Customer requested support follow-up; collect issue details."
            try:
                pending = self.tools.prepare_write("create_support_ticket", principal, {"description": desc})
                audit_event("action_prepared", tenant_id=principal.tenant_id, user_id=principal.user_id,
                            request_id=request_id, action="create_support_ticket", details={"action_id": pending["id"]})
                return self._result("I prepared a support ticket, but have not submitted it. Review and approve the pending action to create it.",
                                    "human_approval", [], request_id, started, "tool-registry",
                                    {"steps": steps}, pending)
            except PermissionError as exc:
                return self._result(str(exc), "tool_denied", [], request_id, started, "tool-registry", {"steps": steps})
            except ValueError as exc:
                return self._result(f"I could not prepare the ticket: {exc}", "tool_error", [], request_id, started, "tool-registry", {"steps": steps})

        # Read-only tools are selected by deterministic intent rules, never by unconstrained code execution.
        if any(p in normalized for p in STATUS_PATTERNS):
            steps += 1
            value = self.tools.execute_read("service_status", principal, {})
            return self._result(f"The {value['service']} is currently {value['status']} (demo status source).",
                                "read_only_tool", [], request_id, started, "tool-registry", {"tool": "service_status", "steps": steps})
        if any(p in normalized for p in ACCOUNT_PATTERNS):
            steps += 1
            try:
                value = self.tools.execute_read("account_overview", principal, {})
                return self._result(f"Your demo account is {value['account']['status']} on the {value['account']['plan']} plan.",
                                    "read_only_tool", [], request_id, started, "tool-registry", {"tool": "account_overview", "steps": steps})
            except (LookupError, PermissionError) as exc:
                return self._result(str(exc), "tool_error", [], request_id, started, "tool-registry", {"steps": steps})
        if any(p in normalized for p in CHURN_PATTERNS):
            steps += 1
            try:
                value = self.tools.execute_read("churn_risk", principal, {})
                return self._result(f"The Month 5 demo model returned churn probability {value['probability']:.3f} (prediction={value['prediction']}, model_version={value['model_version']}). This is a synthetic demo score, not a business decision.",
                                    "month5_model_tool", [], request_id, started, "month5-model-api", {"tool": "churn_risk", "steps": steps})
            except Exception as exc:
                return self._result(f"Churn scoring is currently unavailable: {exc}", "tool_unavailable", [], request_id, started, "month5-model-api", {"steps": steps})

        # Knowledge flow: cache retrieved chunks under tenant-scoped namespace.
        steps += 1
        key = self.cache.key(principal.tenant_id, message, scope="shared-public-kb-v1")
        passages = self.cache.get(key)
        cache_hit = passages is not None
        if passages is None:
            passages = self.retriever.retrieve(message, top_k=self.top_k)
            self.cache.set(key, passages)
        if not passages:
            OBSERVABILITY.add_steps(steps)
            return self._result("I could not find sufficient evidence in the approved knowledge base. Please contact support or provide a more specific question.",
                                "rag_abstain", [], request_id, started, "none", {"steps": steps, "cache_hit": cache_hit})
        steps += 1
        answer = self.answerer.generate(message, passages)
        source_ids = sorted({p.get("source_id", p.get("id", "unknown")) for p in passages})
        answer, safe = validate_answer(answer, source_ids)
        if not safe:
            answer = "I could not produce a safe answer. Please contact support."
        OBSERVABILITY.add_steps(steps)
        if getattr(self.answerer, "used_fallback", False): OBSERVABILITY.add_fallback()
        # An extremely rough local estimation proxy; production must use provider usage metadata/pricing.
        OBSERVABILITY.add_cost((len(message) + sum(len(p.get("text", "")) for p in passages) + len(answer)) / 4 / 1_000_000 * 0.5)
        citations = [{"source_id": p.get("source_id", p.get("id", "unknown")),
                      "chunk_id": p.get("id"), "score": round(float(p.get("score", 0.0)), 4)} for p in passages]
        audit_event("knowledge_answer", tenant_id=principal.tenant_id, user_id=principal.user_id,
                    request_id=request_id, outcome="ok", details={"retriever": self.retriever.name, "citations": len(citations), "cache_hit": cache_hit})
        return self._result(answer, "rag_answer", citations, request_id, started,
                            getattr(self.answerer, "last_provider", getattr(self.answerer, "name", "unknown")),
                            {"steps": steps, "cache_hit": cache_hit, "retriever": self.retriever.name})

    def approve(self, action_id: str, principal: Principal, request_id: str | None = None) -> dict:
        request_id = request_id or str(uuid.uuid4())
        try:
            ticket = self.tools.approve(action_id, principal)
            audit_event("action_approved", tenant_id=principal.tenant_id, user_id=principal.user_id,
                        request_id=request_id, action="create_support_ticket", details={"ticket_id": ticket["ticket_id"]})
            return {"status": "created", "action_id": action_id, "result": ticket, "request_id": request_id}
        except (ValueError, PermissionError) as exc:
            audit_event("action_approval_denied", tenant_id=principal.tenant_id, user_id=principal.user_id,
                        request_id=request_id, action="create_support_ticket", outcome="denied")
            raise

    @staticmethod
    def _result(answer, route, citations, request_id, started, provider, metadata, pending=None):
        return {"answer": answer, "route": route, "citations": citations,
                "requires_approval": pending is not None, "pending_action": pending,
                "request_id": request_id, "latency_ms": round((time.perf_counter()-started)*1000, 3),
                "model_provider": provider, "metadata": metadata}

