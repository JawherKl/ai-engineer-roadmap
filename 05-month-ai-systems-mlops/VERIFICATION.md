# Month 5 — Verification Record

This record distinguishes checks executed in the local build environment from infrastructure steps that require external tools, credentials or paid services.

## Executed checks

| Check | Result | Notes |
|---|---|---|
| Training pipeline | PASS | Reproducible synthetic dataset; 6,000 rows, 4,800 train / 1,200 test. |
| Pytest suite | PASS | 13 tests passed. |
| Python compilation | PASS | `compileall` over API, gRPC, cloud scripts, monitoring and tests. |
| YAML / JSON validation | PASS | 13 YAML files/documents and 2 JSON files parsed. Kubernetes ConfigMap file contains multiple YAML documents and was parsed as a document stream. |
| AWS deployment plan | PASS | SageMaker script dry-run prints intended model, endpoint configuration and endpoint; no resources created. |
| GCP deployment plan | PASS | Vertex AI script dry-run prints model and endpoint plan; no resources created. |
| REST readiness / metrics | PASS | Readiness and Prometheus metrics endpoints returned HTTP 200. |
| SageMaker adapter routes | PASS | `GET /ping` and `POST /invocations` returned HTTP 200 on a local alternate port. |
| Vertex adapter routes | PASS | `GET /health` and `POST /predict` returned HTTP 200 on a local alternate port. |
| Load-test smoke run | PASS | 40/40 successful requests at concurrency 5; 0% errors; 52.57 requests/second; client-observed p50 89.87 ms and p95 165.56 ms in this runner. |

### Model training report

The deterministic educational model uses synthetic SaaS-churn data and a Random Forest classifier. The latest run produced:

- ROC-AUC: `0.74765`
- Accuracy: `0.68333`
- Precision: `0.55787`
- Recall: `0.66667`
- Model version: `1.0.0`

These metrics describe only the generated synthetic dataset. They are not evidence of performance on real customer data.

### Load-test interpretation

The load test used a small 40-request smoke workload and a local API process. It is useful to verify request handling and collect an initial reproducible baseline, not to claim a production capacity limit or latency SLA. Repeat with representative payloads, realistic concurrency, warm/cold model behavior and the target deployment hardware before making capacity decisions.

## Not executed in this environment

| Item | Why it remains unverified |
|---|---|
| Docker image build / Compose stack | Docker Engine is not installed in this execution environment. |
| Kubernetes apply / rollout / HPA behavior | `kubectl` and a Kubernetes cluster are not available. |
| GitHub Actions execution | Workflows are provided and YAML-parsed, but they have not run in the user's GitHub repository. |
| SageMaker / Vertex AI resource creation | Cloud credentials and user-owned AWS/GCP projects are not available. Scripts intentionally default to dry-run; `--execute` was not used. |
| MLflow / Databricks tracking | Optional MLflow client and a Databricks workspace are not available. |
| gRPC runtime | `grpcio` is present, but `grpcio-tools` and generated protobuf stubs are not; the source includes the `.proto` and stub-generation instructions. |
| SageMaker container health on port 8080 | Port 8080 is occupied by the hosted notebook runtime. The provider routes were exercised successfully on a different local port; the Docker image's port-8080 launch contract still requires validation in Docker/SageMaker. |
| Ruff lint | Ruff is not installed here. CI installs it and runs `ruff check --select E9,F`. |

## Reproduce locally

From the Month 5 root:

```bash
python -m pip install -r requirements.txt
cd mini-project/containerized_ml_api
python train_model.py
pytest -q
```

For Docker, Kubernetes and optional services, follow the module-specific README files. Do not run cloud deployment commands with `--execute` until the selected project, identity, permissions, instance type, endpoint cost and cleanup plan have been reviewed.
