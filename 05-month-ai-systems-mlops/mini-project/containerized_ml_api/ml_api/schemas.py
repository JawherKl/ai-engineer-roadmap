from __future__ import annotations
from pydantic import BaseModel, ConfigDict, Field

class CustomerFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")
    monthly_fee: float = Field(ge=0, le=10000)
    tenure_months: int = Field(ge=0, le=600)
    support_tickets: int = Field(ge=0, le=1000)
    sessions_per_month: float = Field(ge=0, le=10000)
    last_login_days_ago: int = Field(ge=0, le=3650)

class PredictionResponse(BaseModel):
    prediction: int = Field(ge=0, le=1)
    probability: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)
    model_name: str
    model_version: str
    request_id: str
    latency_ms: float = Field(ge=0)

class BatchPredictionRequest(BaseModel):
    records: list[CustomerFeatures]

class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
    count: int
    model_version: str
