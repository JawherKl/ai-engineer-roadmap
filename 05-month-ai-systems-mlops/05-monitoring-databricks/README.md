# 05 — Monitoring, Drift & Databricks / MLflow

## Observability signals

- **Metrics:** request volume, latency histogram, error count, model readiness and prediction distribution.
- **Logs:** structured JSON records with timestamp, request ID, route, status and duration. Avoid logging request bodies, raw personal data or secrets.
- **Traces:** distributed spans across API, feature lookup, model inference and downstream services. OpenTelemetry is the portable instrumentation standard.
- **Data quality:** schema validity, missing values, out-of-range values and categorical novelty.
- **Drift:** compare a recent feature window with a reference window. Drift is a warning requiring investigation, not proof that model accuracy has fallen.
- **Model quality:** monitor delayed labels, ROC-AUC / precision / recall, calibration and business outcomes once ground truth arrives.

## Included monitoring stack

- `drift.py`: population stability index and per-feature drift report.
- `prometheus/prometheus.yml`: scrape target for the API `/metrics` endpoint.
- `grafana/`: Prometheus datasource and starter dashboard.
- `mlflow_tracking.py`: optional experiment tracking, metrics, artifact and sklearn model logging.

## Run locally

```bash
cd mini-project/containerized_ml_api
python train_model.py
# in another terminal
uvicorn ml_api.app:app --reload
```

In the Month 5 root, start the local stack with `docker compose -f mini-project/containerized_ml_api/compose.yaml up --build`. Prometheus uses `http://localhost:9090`; Grafana uses `http://localhost:3000`.

To test drift:

```bash
python 05-monitoring-databricks/drift.py
```

To track an experiment, install `requirements-mlflow.txt`, then run:

```bash
cd mini-project/containerized_ml_api
python train_model.py --mlflow --experiment-name month5-churn-service
```

Set `MLFLOW_TRACKING_URI` when using a remote MLflow server or Databricks workspace. For Databricks, use the workspace-provided MLflow tracking integration and a governed Model Registry (Unity Catalog where enabled). Configure credentials through the supported authentication method; never put tokens in source code.

## Drift interpretation and thresholds

The PSI thresholds in `drift.py` (`<0.10`, `0.10–0.25`, `>0.25`) are common heuristics, not universal statistical guarantees. Select thresholds by feature, volume, seasonality and validation experiments. Pair input drift with model quality and business KPIs before retraining.
