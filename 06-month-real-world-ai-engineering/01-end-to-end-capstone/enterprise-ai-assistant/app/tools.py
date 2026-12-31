from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
import secrets, threading
from .month5_client import Month5ModelClient, Month5ServiceError

@dataclass(frozen=True)
class Principal:
    tenant_id: str
    user_id: str
    roles: tuple[str, ...] = ("customer",)

class PendingActionStore:
    def __init__(self):
        self._items = {}
        self._lock = threading.RLock()
    def create(self, principal: Principal, action: str, payload: dict, ttl_minutes: int = 10) -> dict:
        action_id = secrets.token_urlsafe(18)
        expires = datetime.now(timezone.utc) + timedelta(minutes=ttl_minutes)
        item = {"id": action_id, "tenant_id": principal.tenant_id, "user_id": principal.user_id,
                "action": action, "payload": payload, "status": "pending", "expires_at": expires,
                "summary": payload.get("summary", action)}
        with self._lock: self._items[action_id] = item
        return {"id": action_id, "action": action, "summary": item["summary"], "expires_at": expires.isoformat()}
    def consume(self, action_id: str, principal: Principal) -> dict:
        with self._lock:
            item = self._items.get(action_id)
            if item is None: raise ValueError("pending action not found")
            if item["tenant_id"] != principal.tenant_id or item["user_id"] != principal.user_id:
                raise PermissionError("action belongs to a different principal")
            if item["status"] != "pending": raise ValueError("action is not pending")
            if item["expires_at"] < datetime.now(timezone.utc):
                item["status"] = "expired"
                raise ValueError("pending action expired")
            item["status"] = "approved"
            return dict(item)

class TicketStore:
    def __init__(self): self._tickets = []; self._lock = threading.Lock()
    def create(self, tenant_id: str, user_id: str, description: str) -> dict:
        with self._lock:
            ticket = {"ticket_id": f"SUP-{len(self._tickets)+1001}", "tenant_id": tenant_id,
                      "user_id": user_id, "description": description, "status": "open"}
            self._tickets.append(ticket)
            return dict(ticket)

class ToolRegistry:
    """Hard-coded allowlist; side-effecting tools are approval-gated."""
    def __init__(self, pending: PendingActionStore | None = None, tickets: TicketStore | None = None,
                 month5_client: Month5ModelClient | None = None):
        self.pending = pending or PendingActionStore()
        self.tickets = tickets or TicketStore()
        self.month5_client = month5_client or Month5ModelClient(None)
        self.demo_accounts = {
            "customer-001": {"plan": "pro", "status": "active", "region": "eu"},
            "customer-002": {"plan": "basic", "status": "active", "region": "eu"},
        }
        self.demo_features = {
            "customer-001": {"monthly_fee": 79.0, "tenure_months": 18, "support_tickets": 1,
                             "sessions_per_month": 20, "last_login_days_ago": 2},
            "customer-002": {"monthly_fee": 29.0, "tenure_months": 3, "support_tickets": 5,
                             "sessions_per_month": 2, "last_login_days_ago": 31},
        }
        self.allowed_read_tools = {"service_status", "account_overview", "churn_risk"}
        self.approval_required_tools = {"create_support_ticket"}

    def execute_read(self, name: str, principal: Principal, args: dict) -> dict:
        if name not in self.allowed_read_tools: raise PermissionError("tool is not allowlisted for read execution")
        if name == "service_status":
            return {"service": "SaaS support platform", "status": "operational", "source": "demo-status"}
        if name == "account_overview":
            account = self.demo_accounts.get(principal.user_id)
            if account is None: raise LookupError("no demo account is associated with this principal")
            return {"account": account}
        if name == "churn_risk":
            features = self.demo_features.get(principal.user_id)
            if features is None: raise LookupError("no synthetic feature row for this demo principal")
            return self.month5_client.predict(features)
        raise ValueError("unknown tool")

    def prepare_write(self, name: str, principal: Principal, args: dict) -> dict:
        if name not in self.approval_required_tools: raise PermissionError("tool is not approval-gated")
        if "support" not in principal.roles and "admin" not in principal.roles:
            raise PermissionError("support role required to create a ticket")
        description = str(args.get("description", "")).strip()
        if not description or len(description) > 1000: raise ValueError("ticket description must be 1–1000 characters")
        return self.pending.create(principal, name, {"description": description, "summary": description[:120]})

    def approve(self, action_id: str, principal: Principal) -> dict:
        item = self.pending.consume(action_id, principal)
        if item["action"] != "create_support_ticket": raise ValueError("unsupported pending action")
        return self.tickets.create(principal.tenant_id, principal.user_id, item["payload"]["description"])
