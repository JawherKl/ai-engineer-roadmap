from __future__ import annotations
from pydantic import BaseModel, Field, ConfigDict
from typing import Any

class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = Field(default=None, max_length=128)

class Citation(BaseModel):
    source_id: str
    chunk_id: str | None = None
    score: float | None = None

class PendingAction(BaseModel):
    id: str
    action: str
    summary: str
    expires_at: str

class ChatResponse(BaseModel):
    answer: str
    route: str
    citations: list[Citation] = []
    requires_approval: bool = False
    pending_action: PendingAction | None = None
    request_id: str
    latency_ms: float
    model_provider: str
    metadata: dict[str, Any] = {}

class ApprovalResponse(BaseModel):
    status: str
    action_id: str
    result: dict[str, Any]
    request_id: str
