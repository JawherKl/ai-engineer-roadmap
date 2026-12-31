from __future__ import annotations
import argparse, json, time
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from ml_api.model import FEATURE_NAMES

MODEL_VERSION = "1.0.0"

def generate_training_data(n: int = 6000, seed: int = 42):
    """Synthetic SaaS customer data for the reproducible learning API."""
    rng = np.random.default_rng(seed)
    monthly_fee = rng.uniform(15, 150, n)
    tenure = rng.integers(0, 72, n)
    support = rng.poisson(1.8, n).clip(0, 12)
    sessions = rng.gamma(3.0, 3.0, n).clip(0, 50)
    last_login = rng.integers(0, 90, n)
    # A transparent synthetic risk process; not a claim about actual customer behavior.
    score = (-2.2 + 0.34 * support + 0.035 * last_login - 0.035 * sessions
             - 0.018 * tenure + 0.003 * monthly_fee)
    probability = 1.0 / (1.0 + np.exp(-score))
    churn = rng.binomial(1, probability)
    X = np.column_stack([monthly_fee, tenure, support, sessions, last_login]).astype(float)
    return X, churn.astype(int)

def train(output_dir: Path) -> dict:
    started = time.perf_counter()
    X, y = generate_training_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(n_estimators=160, max_depth=9, min_samples_leaf=8,
                                   class_weight="balanced", random_state=42, n_jobs=1)
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    report = {
        "model_name": "saas-churn-risk", "model_version": MODEL_VERSION,
        "dataset": "synthetic_saas_churn", "n_samples": int(len(y)),
        "n_train": int(len(y_train)), "n_test": int(len(y_test)),
        "positive_rate": round(float(y.mean()), 5),
        "metrics": {
            "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 5),
            "accuracy": round(float(accuracy_score(y_test, predictions)), 5),
            "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 5),
            "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 5),
        },
        "fit_seconds": round(time.perf_counter() - started, 4),
        "feature_names": FEATURE_NAMES,
        "data_notice": "Synthetic educational data; not suitable for production decisions.",
    }
    artifact_dir = output_dir / "ml_api" / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "outputs").mkdir(parents=True, exist_ok=True)
    bundle = {"model": model, "model_name": "saas-churn-risk", "model_version": MODEL_VERSION,
              "threshold": 0.5, "feature_names": FEATURE_NAMES, "training_report": report}
    joblib.dump(bundle, artifact_dir / "model.joblib")
    (output_dir / "outputs" / "training_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--mlflow", action="store_true")
    parser.add_argument("--experiment-name", default="month5-churn-service")
    args = parser.parse_args()
    report = train(args.output_dir)
    if args.mlflow:
        try:
            import mlflow
            import mlflow.sklearn
        except ImportError as exc:
            raise SystemExit("MLflow not installed. Run pip install -r ../../requirements-mlflow.txt") from exc
        bundle = joblib.load(args.output_dir / "ml_api" / "artifacts" / "model.joblib")
        mlflow.set_experiment(args.experiment_name)
        with mlflow.start_run() as run:
            mlflow.log_params({"model_version": MODEL_VERSION, "n_estimators": 160,
                               "max_depth": 9, "min_samples_leaf": 8, "threshold": 0.5})
            mlflow.log_metrics(report["metrics"])
            mlflow.log_dict(report, "training_report.json")
            mlflow.sklearn.log_model(bundle["model"], name="churn-model")
            print(f"MLflow run ID: {run.info.run_id}")

if __name__ == "__main__":
    main()
