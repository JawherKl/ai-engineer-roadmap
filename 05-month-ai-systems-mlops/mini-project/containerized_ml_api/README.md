# Mini-project — Containerized ML API

A production-shaped reference service for a binary churn-risk classifier. It trains a deterministic synthetic dataset, persists a versioned model bundle, serves single and batch inference through FastAPI, and exposes Prometheus metrics. The ZIP intentionally excludes the generated pickle artifact: run `python train_model.py` in your environment to create a compatible local model bundle.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r ../../requirements.txt
python train_model.py
uvicorn ml_api.app:app --reload
```

## Train / track

```bash
python train_model.py --output-dir outputs
python train_model.py --mlflow --experiment-name month5-churn-service
```

MLflow is optional: install `pip install -r ../../requirements-mlflow.txt` and configure `MLFLOW_TRACKING_URI`.

## Test and call

```bash
pytest -q
curl http://127.0.0.1:8000/health/ready
curl -X POST http://127.0.0.1:8000/v1/predict -H 'Content-Type: application/json' \
  -d '{"monthly_fee":49,"tenure_months":8,"support_tickets":4,"sessions_per_month":3,"last_login_days_ago":27}'
```

## Cloud-compatible container routes

SageMaker uses the dedicated `Dockerfile.sagemaker` build (port 8080, root user as required by the managed hosting contract). Vertex AI uses the regular non-root Dockerfile with custom prediction route `/predict`, health route `/health` and serving port 8000. The cloud scripts are dry-run by default; consult each provider runbook before enabling `--execute`.

## Docker Compose

```bash
docker compose up --build
```

API: `localhost:8000`; Prometheus: `localhost:9090`; Grafana: `localhost:3000` (admin / local-learning-only-password in Compose). Change credentials before exposing the stack beyond localhost.

## Model contract

Feature order is defined centrally in `ml_api/model.py`. Requests use named JSON fields, which are validated by Pydantic and transformed into the canonical array order before prediction. The response includes `prediction`, `probability`, `threshold`, `model_version`, `request_id` and `latency_ms`. Provider adapters also expose `GET /ping` + `POST /invocations` for SageMaker and `GET /health` + `POST /predict` for Vertex AI custom containers.

## Load-test baseline

With the API running, execute `python load_test.py --requests 200 --concurrency 10`. It reports throughput, success/error count and p50/p95 client-observed latency. Repeat on the same machine / runtime / payload when comparing versions; this small script is a learning benchmark, not a capacity test.

## Replace the synthetic training data

The Month 2 work produced a cleaned churn table and canonical engineered features. To train on it, change `generate_training_data()` in `train_model.py` to load that CSV, retain the same feature names/order and split train/test before fitting. Keep the final test split isolated. Do not create online training from API request traffic.
