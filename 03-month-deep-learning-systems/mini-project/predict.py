"""Score new customer rows with the saved Month 3 MLP inference artifact."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from implementations.models import TabularMLP  # noqa: E402
from pytorch_churn_pipeline.features import engineer_features  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=HERE / "outputs" / "churn_mlp_inference.pt")
    parser.add_argument("--output-csv", type=Path, default=None)
    args = parser.parse_args()
    if not args.input_csv.exists():
        raise FileNotFoundError(args.input_csv)
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}. Run run_pipeline.py first.")

    raw = pd.read_csv(args.input_csv)
    X, _, feature_names = engineer_features(raw.assign(churned=raw.get("churned", 0)))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    expected = checkpoint["feature_names"]
    if feature_names != expected:
        raise ValueError(f"Feature order mismatch. Checkpoint expects {expected}; got {feature_names}")
    model = TabularMLP(
        input_dim=int(checkpoint["input_dim"]),
        hidden_dims=tuple(int(v) for v in checkpoint["hidden_dims"]),
        dropout=float(checkpoint["dropout"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    mean = checkpoint["scaler_mean"].numpy()
    scale = checkpoint["scaler_scale"].numpy()
    scale[scale == 0] = 1.0
    X_scaled = ((X - mean) / scale).astype(np.float32)
    with torch.no_grad():
        probability = torch.sigmoid(model(torch.from_numpy(X_scaled))).numpy()
    threshold = float(checkpoint["threshold"])
    result = raw.copy()
    result["churn_probability"] = probability
    result["predicted_at_risk"] = (probability >= threshold).astype(int)
    result["decision_threshold"] = threshold
    if args.output_csv:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.output_csv, index=False)
        print(f"Saved scores to {args.output_csv}")
    print(result[["churn_probability", "predicted_at_risk", "decision_threshold"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
