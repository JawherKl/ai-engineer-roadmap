"""CLI entrypoint for the Month 2 churn mini-project.

Run: python run_pipeline.py
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from tabular_ml_pipeline import run_churn_pipeline  # noqa: E402


if __name__ == "__main__":
    run_churn_pipeline(out_dir=HERE / "outputs")