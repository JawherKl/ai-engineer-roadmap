"""EDA + statistical evidence helpers for the Month 1 case study."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    out = df.drop_duplicates(subset="customer_id", keep="first").copy()
    # Median imputation for skewed count feature (documented choice).
    out["support_tickets"] = out["support_tickets"].fillna(out["support_tickets"].median())
    out["annual_revenue"] = out["monthly_fee"] * 12
    return out


def profile_data(df: pd.DataFrame) -> dict:
    return {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "missing": {k: int(v) for k, v in df.isna().sum().items()},
        "dtypes": {k: str(v) for k, v in df.dtypes.items()},
        "churn_rate": float(df["churned"].mean()),
        "mrr": float(df["monthly_fee"].sum()),
    }


def welch_t_test(df: pd.DataFrame, value_col: str, group_col: str) -> dict:
    a = df.loc[df[group_col] == 1, value_col].dropna()
    b = df.loc[df[group_col] == 0, value_col].dropna()
    t, p = stats.ttest_ind(a, b, equal_var=False)
    return {
        "t": float(t),
        "p_value": float(p),
        "mean_group1": float(a.mean()),
        "mean_group0": float(b.mean()),
    }


def chi_square_plan_churn(df: pd.DataFrame) -> dict:
    table = pd.crosstab(df["plan"], df["churned"])
    chi2, p, dof, expected = stats.chi2_contingency(table)
    return {"chi2": float(chi2), "p_value": float(p), "dof": int(dof)}


def correlation_matrix(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    return df[numeric_cols].corr().round(3)


def ols_churn_drivers(df: pd.DataFrame) -> dict:
    """Linear probability model via least squares (ties Month 1 linear algebra to the case)."""
    features = pd.get_dummies(
        df[[
            "plan", "monthly_fee", "tenure_months",
            "support_tickets", "sessions_per_month", "last_login_days_ago",
        ]],
        columns=["plan"], drop_first=True,
    )
    X = np.column_stack([np.ones(len(features)), features.to_numpy(dtype=float)])
    y = df["churned"].to_numpy(dtype=float)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    names = ["intercept"] + list(features.columns)
    return {name: float(np.round(c, 4)) for name, c in zip(names, coef)}