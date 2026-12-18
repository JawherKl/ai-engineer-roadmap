"""Synthetic SaaS churn dataset generator for the Month 1 value-engineering case."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_churn_data(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    plan = rng.choice(["basic", "pro", "enterprise"], size=n, p=[0.55, 0.32, 0.13])
    monthly_fee = np.select(
        [plan == "basic", plan == "pro", plan == "enterprise"],
        [19.0, 49.0, 199.0],
    )

    tenure_months = rng.integers(1, 37, size=n)          # 1..36
    support_tickets = rng.poisson(2.0, size=n)
    sessions_per_month = rng.poisson(12.0, size=n)
    last_login_days_ago = rng.integers(0, 60, size=n)

    # ~15–75% of accounts enter a low-usage state (leading churn indicator).
    p_drop = np.clip(0.15 + 0.04 * (support_tickets - 2), 0.05, 0.75)
    usage_drop = rng.random(n) < p_drop
    sessions_per_month = np.where(usage_drop, rng.poisson(3.0, size=n), sessions_per_month)
    last_login_days_ago = np.where(usage_drop, rng.integers(20, 60, size=n), last_login_days_ago)

    logit = (
        -1.6
        + 0.55 * (support_tickets - 2)
        - 0.05 * (sessions_per_month - 12)
        + 0.03 * (last_login_days_ago - 10)
        - 0.04 * (tenure_months - 18)
        + 0.70 * (plan == "basic")
        - 0.50 * (plan == "enterprise")
    )
    churn_prob = _sigmoid(logit)
    churned = rng.random(n) < churn_prob

    df = pd.DataFrame({
        "customer_id": [f"C{i:06d}" for i in range(n)],
        "plan": plan,
        "monthly_fee": monthly_fee,
        "tenure_months": tenure_months,
        "support_tickets": support_tickets,
        "sessions_per_month": sessions_per_month,
        "last_login_days_ago": last_login_days_ago,
        "churned": churned.astype(int),
    })

    # Inject realistic messiness: duplicate accounts + missing support tickets.
    dup_idx = rng.choice(n, size=max(1, n // 200), replace=False)
    df = pd.concat([df, df.iloc[dup_idx]], ignore_index=True)
    miss_idx = rng.choice(len(df), size=max(1, len(df) // 100), replace=False)
    df.loc[miss_idx, "support_tickets"] = np.nan
    return df