"""Entry point: generate data → clean → EDA → stats → value report."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from data_generator import generate_churn_data
from eda_analysis import (
    clean_data, profile_data, welch_t_test,
    chi_square_plan_churn, correlation_matrix, ols_churn_drivers,
)
from value_report import build_value_report


def main(out_dir: str = "outputs") -> None:
    out = Path(out_dir)
    out.mkdir(exist_ok=True)

    raw = generate_churn_data(n=5000, seed=42)
    print(
        f"Raw rows: {len(raw):,} | duplicate ids: {raw['customer_id'].duplicated().sum()} "
        f"| missing cells: {int(raw.isna().sum().sum())}"
    )

    df = clean_data(raw)
    prof = profile_data(df)
    print("\n=== Data Profile ===")
    print(json.dumps(prof, indent=2))

    print("\n=== Statistical Evidence ===")
    print("Welch t-test (monthly_fee by churn):",
          {k: round(v, 4) for k, v in welch_t_test(df, "monthly_fee", "churned").items()})
    print("Chi-square (plan × churn):",
          {k: round(v, 4) if isinstance(v, float) else v
           for k, v in chi_square_plan_churn(df).items()})

    numeric = [
        "monthly_fee", "tenure_months", "support_tickets",
        "sessions_per_month", "last_login_days_ago", "churned",
    ]
    corr = correlation_matrix(df, numeric)
    print("\nCorrelation matrix:\n", corr)

    print("\n=== OLS Churn Drivers (linear probability model) ===")
    print(json.dumps(ols_churn_drivers(df), indent=2))

    report = build_value_report(df)
    print("\n=== Value Engineering Report ===")
    print(json.dumps(report, indent=2))

    (out / "month1_value_report.json").write_text(
        json.dumps({"profile": prof, "value_report": report}, indent=2)
    )
    df.to_csv(out / "clean_churn_data.csv", index=False)
    corr.to_csv(out / "correlation_matrix.csv")
    print(f"\n✅ Outputs saved to: {out.resolve()}")


if __name__ == "__main__":
    main()