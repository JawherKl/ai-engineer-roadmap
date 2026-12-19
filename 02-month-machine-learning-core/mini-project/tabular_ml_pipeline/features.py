"""Feature engineering for the churn dataset."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Canonical feature order — models trained with this must use the same order
BASE_COLS = [
    "monthly_fee", "tenure_months", "support_tickets",
    "sessions_per_month", "last_login_days_ago",
    "support_intensity", "engagement_score", "is_inactive", "log_fee",
]
PLAN_COLS = ["plan_basic", "plan_pro"]
FEATURE_NAMES = BASE_COLS + PLAN_COLS


def engineer_features(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return (X, y, feature_names) with canonical ordering."""
    out = df.copy()

    plan_dummies = pd.get_dummies(out["plan"], prefix="plan", drop_first=True).astype(float)
    for c in PLAN_COLS:
        if c not in plan_dummies.columns:
            plan_dummies[c] = 0.0
    plan_dummies = plan_dummies[PLAN_COLS]

    out["support_intensity"] = out["support_tickets"] / (out["tenure_months"] + 1)
    out["engagement_score"] = out["sessions_per_month"] / (out["last_login_days_ago"] + 1)
    out["is_inactive"] = (out["last_login_days_ago"] > 14).astype(float)
    out["log_fee"] = np.log1p(out["monthly_fee"])

    features = pd.concat([out[BASE_COLS].astype(float), plan_dummies], axis=1)
    features = features[FEATURE_NAMES]  # enforce order

    y = out["churned"].astype(int).to_numpy()
    return features.to_numpy(dtype=float), y, FEATURE_NAMES