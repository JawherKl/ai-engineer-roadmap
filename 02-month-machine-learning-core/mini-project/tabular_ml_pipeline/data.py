"""Load churn data — always returns the Month 1 cleaned DataFrame."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


def load_churn_data() -> pd.DataFrame:
    """Load Month 1 cleaned data; regenerate deterministically if missing."""
    repo_root = Path(__file__).resolve().parents[3]  # → repo root
    month1_out = (repo_root / "01-month-core-foundations" / "mini-project"
                  / "outputs" / "clean_churn_data.csv")

    if month1_out.exists():
        return pd.read_csv(month1_out)

    month1_dir = repo_root / "01-month-core-foundations" / "mini-project"
    sys.path.insert(0, str(month1_dir))
    try:
        from data_generator import generate_churn_data  # type: ignore
        from eda_analysis import clean_data  # type: ignore
        return clean_data(generate_churn_data(n=5000, seed=42))
    finally:
        sys.path.pop(0)