"""Optional helper for MLflow 3.x experiment logging."""
from __future__ import annotations
from typing import Any


def log_sklearn_run(model: Any, params: dict, metrics: dict, artifact_name: str = "churn-model") -> str:
    """Log a trained sklearn estimator. Requires optional MLflow dependency/configuration."""
    try:
        import mlflow
        import mlflow.sklearn
    except ImportError as exc:
        raise RuntimeError("Install requirements-mlflow.txt to enable MLflow tracking") from exc
    with mlflow.start_run() as run:
        mlflow.log_params(params)
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        mlflow.sklearn.log_model(model, name=artifact_name)
        return run.info.run_id

if __name__ == "__main__":
    print("Import log_sklearn_run from your training script; set MLFLOW_TRACKING_URI first.")
