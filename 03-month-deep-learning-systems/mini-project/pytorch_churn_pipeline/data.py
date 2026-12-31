"""Load the shared Month 1 cleaned churn dataset."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {
    "monthly_fee", "tenure_months", "support_tickets", "sessions_per_month",
    "last_login_days_ago", "plan", "churned",
}


def _validate(df: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Churn dataset is missing required columns: {sorted(missing)}")
    out = df.copy()
    out["churned"] = out["churned"].astype(int)
    if not set(out["churned"].dropna().unique()).issubset({0, 1}):
        raise ValueError("'churned' must be binary (0/1)")
    return out.reset_index(drop=True)


def load_churn_data(repo_root: str | Path | None = None,
                    csv_path: str | Path | None = None) -> pd.DataFrame:
    """Read Month 1's clean CSV; otherwise regenerate with Month 1's own functions."""
    if repo_root is None:
        repo_root = Path(__file__).resolve().parents[3]
    repo_root = Path(repo_root).resolve()
    default_csv = repo_root / "01-month-core-foundations" / "mini-project" / "outputs" / "clean_churn_data.csv"
    source = Path(csv_path).expanduser().resolve() if csv_path else default_csv
    if source.exists():
        return _validate(pd.read_csv(source))

    month1_dir = repo_root / "01-month-core-foundations" / "mini-project"
    if not month1_dir.exists():
        raise FileNotFoundError(
            f"Could not find {source} or Month 1 mini-project at {month1_dir}. "
            "Merge/copy Month 1 into the same repository, or pass --data with the cleaned CSV."
        )
    sys.path.insert(0, str(month1_dir))
    try:
        generator = importlib.import_module("data_generator")
        analysis = importlib.import_module("eda_analysis")
        raw = generator.generate_churn_data(n=5000, seed=42)
        cleaned = analysis.clean_data(raw)
        return _validate(cleaned)
    except Exception as exc:
        raise RuntimeError(
            "The Month 1 CSV is missing and its data_generator/eda_analysis fallback failed. "
            "Generate clean_churn_data.csv in Month 1 or pass --data."
        ) from exc
    finally:
        sys.path.pop(0)
