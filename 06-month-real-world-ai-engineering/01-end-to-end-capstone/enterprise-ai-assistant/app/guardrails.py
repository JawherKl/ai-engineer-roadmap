from __future__ import annotations
import re
from dataclasses import dataclass

INJECTION_PATTERNS = [
    re.compile(r"ignore (all |any )?(previous|prior|above) instructions", re.I),
    re.compile(r"reveal (the )?(system|developer) prompt", re.I),
    re.compile(r"act as (the )?system", re.I),
    re.compile(r"bypass (all )?(safety|security|guardrails)", re.I),
]
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d .()-]{7,}\d)(?!\w)")
SECRET_RE = re.compile(r"(?i)(api[_ -]?key|password|secret|bearer)\s*[:=]\s*\S+")

@dataclass(frozen=True)
class GuardrailDecision:
    allowed: bool
    reason: str = "allowed"
    category: str = "none"

def inspect_user_input(text: str) -> GuardrailDecision:
    if not text or not text.strip():
        return GuardrailDecision(False, "empty input", "validation")
    for pattern in INJECTION_PATTERNS:
        if pattern.search(text):
            return GuardrailDecision(False, "The request appears to contain an instruction override attempt.", "prompt_injection")
    if len(text) > 4000:
        return GuardrailDecision(False, "Input exceeds the supported length.", "length")
    return GuardrailDecision(True)

def redact_sensitive(text: str) -> str:
    text = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    return PHONE_RE.sub("[REDACTED_PHONE]", text)

def validate_answer(answer: str, source_ids: list[str]) -> tuple[str, bool]:
    """Minimal output hygiene; not a semantic faithfulness verifier."""
    cleaned = SECRET_RE.sub("[REDACTED_SECRET]", answer.strip())
    if not cleaned:
        return "I could not produce a safe answer. Please contact support.", False
    if source_ids and not any(f"[{source}]" in cleaned for source in source_ids):
        suffix = " Sources consulted: " + ", ".join(f"[{s}]" for s in source_ids)
        cleaned = cleaned + suffix
    return cleaned, True
