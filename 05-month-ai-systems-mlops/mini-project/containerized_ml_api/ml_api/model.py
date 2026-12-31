from __future__ import annotations
from pathlib import Path
from typing import Any
import joblib
import numpy as np

FEATURE_NAMES = [
    "monthly_fee", "tenure_months", "support_tickets",
    "sessions_per_month", "last_login_days_ago",
]
MODEL_NAME = "saas-churn-risk"

class ModelNotReady(RuntimeError):
    pass

class ModelBundle:
    def __init__(self, model: Any, model_version: str, threshold: float = 0.5):
        self.model = model
        self.model_version = str(model_version)
        self.threshold = float(threshold)

    @classmethod
    def load(cls, path: str | Path) -> "ModelBundle":
        source = Path(path)
        if not source.is_file():
            raise ModelNotReady(f"Model artifact not found: {source}. Run python train_model.py")
        payload = joblib.load(source)
        if not isinstance(payload, dict) or "model" not in payload:
            raise ModelNotReady("Model artifact has an invalid bundle format")
        if payload.get("feature_names") != FEATURE_NAMES:
            raise ModelNotReady("Model feature schema does not match API schema")
        return cls(payload["model"], payload.get("model_version", "unknown"), payload.get("threshold", 0.5))

    def predict_probabilities(self, records: list[dict]) -> np.ndarray:
        if not records:
            raise ValueError("records cannot be empty")
        X = np.asarray([[row[name] for name in FEATURE_NAMES] for row in records], dtype=float)
        probs = np.asarray(self.model.predict_proba(X)[:, 1], dtype=float)
        if probs.shape != (len(records),) or not np.isfinite(probs).all():
            raise RuntimeError("Model returned invalid prediction values")
        return np.clip(probs, 0.0, 1.0)
