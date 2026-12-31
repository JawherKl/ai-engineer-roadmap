from __future__ import annotations
import json, logging, time
from .guardrails import redact_sensitive

logger = logging.getLogger("enterprise_ai_assistant.audit")

def audit_event(event: str, *, tenant_id: str, user_id: str, request_id: str,
                action: str | None = None, outcome: str = "ok", details: dict | None = None):
    payload = {"event": event, "tenant_id": tenant_id, "user_id": user_id,
               "request_id": request_id, "action": action, "outcome": outcome,
               "timestamp_unix": round(time.time(), 3), "details": details or {}}
    # Never log raw message bodies by default. Scrub any text fields in optional details.
    safe_details = {}
    for key, value in payload["details"].items():
        safe_details[key] = redact_sensitive(str(value)) if isinstance(value, str) else value
    payload["details"] = safe_details
    logger.info(json.dumps(payload, ensure_ascii=False, default=str))
