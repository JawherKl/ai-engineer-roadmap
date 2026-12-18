"""Quantify business impact of a retention campaign (Value Engineering)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def bootstrap_ci(values, stat_fn=np.mean, n_boot: int = 2000,
                 alpha: float = 0.05, seed: int = 42):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    n = len(values)
    boots = np.array([
        stat_fn(rng.choice(values, size=n, replace=True))
        for _ in range(n_boot)
    ])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def at_risk_mask(df: pd.DataFrame, ticket_threshold: int = 3,
                 login_threshold: int = 20) -> pd.Series:
    return (
        (df["support_tickets"] >= ticket_threshold)
        & (df["last_login_days_ago"] >= login_threshold)
    )


def build_value_report(
    df: pd.DataFrame,
    campaign_cost_per_customer: float = 5.0,
    uplift_rate: float = 0.25,
    ticket_threshold: int = 3,
    login_threshold: int = 20,
) -> dict:
    mask = at_risk_mask(df, ticket_threshold, login_threshold)
    profile = df[mask]
    active_at_risk = df[mask & (df["churned"] == 0)]

    segment_churn_rate = float(profile["churned"].mean()) if len(profile) else 0.0
    lo, hi = bootstrap_ci(profile["churned"].values) if len(profile) else (0.0, 0.0)

    expected_churners = len(active_at_risk) * segment_churn_rate
    saved_customers = expected_churners * uplift_rate
    avg_fee = float(active_at_risk["monthly_fee"].mean()) if len(active_at_risk) else 0.0
    saved_mrr = saved_customers * avg_fee
    annual_saved = saved_mrr * 12
    campaign_cost = len(active_at_risk) * campaign_cost_per_customer
    net_benefit = annual_saved - campaign_cost
    roi = (net_benefit / campaign_cost) if campaign_cost else float("inf")

    return {
        "segment_definition": {
            "support_tickets_gte": ticket_threshold,
            "last_login_days_ago_gte": login_threshold,
        },
        "segment_size": int(len(profile)),
        "active_at_risk_customers": int(len(active_at_risk)),
        "segment_churn_rate": round(segment_churn_rate, 4),
        "segment_churn_rate_ci95": [round(lo, 4), round(hi, 4)],
        "expected_churners_next_cycle": round(expected_churners, 1),
        "assumed_campaign_uplift_rate": uplift_rate,
        "expected_customers_saved": round(saved_customers, 1),
        "avg_monthly_fee_segment": round(avg_fee, 2),
        "monthly_mrr_saved": round(saved_mrr, 2),
        "annualized_revenue_saved": round(annual_saved, 2),
        "campaign_cost": round(campaign_cost, 2),
        "net_annual_benefit": round(net_benefit, 2),
        "roi_pct": round(roi * 100, 1) if np.isfinite(roi) else None,
    }