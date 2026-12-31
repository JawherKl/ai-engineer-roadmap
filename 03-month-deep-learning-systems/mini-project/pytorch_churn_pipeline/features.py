"""Month 2-compatible feature engineering plus a clearly labelled sequence simulator."""
from __future__ import annotations

import numpy as np
import pandas as pd

BASE_COLS = [
    "monthly_fee", "tenure_months", "support_tickets", "sessions_per_month",
    "last_login_days_ago", "support_intensity", "engagement_score", "is_inactive", "log_fee",
]
PLAN_COLS = ["plan_basic", "plan_pro"]
FEATURE_NAMES = BASE_COLS + PLAN_COLS


def engineer_features(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return X, binary target and the canonical Month 2 feature order."""
    required = {"monthly_fee", "tenure_months", "support_tickets", "sessions_per_month",
                "last_login_days_ago", "plan", "churned"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing churn columns: {sorted(missing)}")
    out = df.copy()
    plan_dummies = pd.get_dummies(out["plan"], prefix="plan", drop_first=True).astype(float)
    for col in PLAN_COLS:
        if col not in plan_dummies.columns:
            plan_dummies[col] = 0.0
    plan_dummies = plan_dummies[PLAN_COLS]
    out["support_intensity"] = out["support_tickets"] / (out["tenure_months"] + 1.0)
    out["engagement_score"] = out["sessions_per_month"] / (out["last_login_days_ago"] + 1.0)
    out["is_inactive"] = (out["last_login_days_ago"] > 14).astype(float)
    out["log_fee"] = np.log1p(out["monthly_fee"].clip(lower=0))
    features = pd.concat([out[BASE_COLS].astype(float), plan_dummies], axis=1)[FEATURE_NAMES]
    X = features.to_numpy(dtype=np.float32)
    y = out["churned"].astype(int).to_numpy(dtype=np.int64)
    if not np.isfinite(X).all():
        raise ValueError("Feature matrix contains NaN or infinite values; clean data before training")
    return X, y, FEATURE_NAMES.copy()


def synthesize_usage_sequences(df: pd.DataFrame, time_steps: int = 12, seed: int = 42) -> np.ndarray:
    """Create a synthetic 12-step customer activity sequence from Month 2 aggregates.

    This simulator intentionally does not read the target column. It uses aggregate
    predictors and noise to make an educational temporal proxy. It is not real history.
    Output shape: [customers, time_steps, 3] = [sessions, support_load, inactivity_recency].
    """
    if time_steps < 2:
        raise ValueError("time_steps must be >= 2")
    required = {"sessions_per_month", "support_tickets", "last_login_days_ago"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns for sequence synthesis: {sorted(missing)}")
    rng = np.random.default_rng(seed)
    n = len(df)
    timeline = np.linspace(0.0, 1.0, time_steps, dtype=np.float32)
    sequences = np.zeros((n, time_steps, 3), dtype=np.float32)
    sessions = df["sessions_per_month"].to_numpy(dtype=float)
    tickets = df["support_tickets"].to_numpy(dtype=float)
    last_login = df["last_login_days_ago"].to_numpy(dtype=float)
    for i in range(n):
        # Aggregate recency and low usage imply a stronger simulated downward activity slope.
        decline = np.clip(last_login[i] / 60.0, 0.0, 1.0) * 0.55
        low_usage = np.clip((12.0 - sessions[i]) / 12.0, 0.0, 1.0) * 0.20
        activity = sessions[i] * (1.0 - (decline + low_usage) * timeline)
        activity += rng.normal(0.0, max(0.15, sessions[i] * 0.05), time_steps)
        support_mean = max(0.0, tickets[i] / 12.0)
        support = support_mean * (0.85 + 0.3 * timeline) + rng.normal(0.0, 0.12, time_steps)
        recency = last_login[i] * (0.85 + 0.30 * timeline) + rng.normal(0.0, 1.5, time_steps)
        sequences[i, :, 0] = np.log1p(np.maximum(activity, 0.0))
        sequences[i, :, 1] = np.log1p(np.maximum(support, 0.0))
        sequences[i, :, 2] = np.log1p(np.maximum(recency, 0.0))
    return sequences
