"""CLI entrypoint for the Month 3 PyTorch churn mini-project."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
MONTH_ROOT = HERE.parent
sys.path.insert(0, str(MONTH_ROOT))

from pytorch_churn_pipeline.pipeline import run_churn_pipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=None, help="Optional path to Month 1 cleaned churn CSV")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    args = parser.parse_args()
    run_churn_pipeline(
        repo_root=MONTH_ROOT.parent,
        data_path=args.data,
        out_dir=HERE / "outputs",
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        device=args.device,
    )


if __name__ == "__main__":
    main()
