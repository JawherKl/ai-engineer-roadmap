# Month 5 — AI Systems & MLOps

> **Goal:** move an ML model from a notebook into a reliable, observable, reproducible service. This month connects model training, packaging, serving, infrastructure, automation, cloud deployment and monitoring.

This folder follows the Month 5 roadmap: **FastAPI / REST / gRPC / async inference / batching; Docker / Kubernetes; GitHub Actions CI/CD; AWS / GCP; model drift / latency / error logging; MLflow / Databricks.** The roadmap's final deliverable is a Dockerized FastAPI service with CI/CD, health checks and metrics.

Local implementation checks and infrastructure limitations are recorded in [`VERIFICATION.md`](./VERIFICATION.md).

## Learning outcomes

- [ ] Serve a versioned model through a validated FastAPI REST API.
- [ ] Implement async request handling, bounded batch inference and optional runnable gRPC unary/streaming inference.
- [ ] Build a small, secure, reproducible Docker image and run it with Docker Compose.
- [ ] Deploy the service to Kubernetes with probes, resource requests/limits, configuration and autoscaling.
- [ ] Automate tests and image publishing with GitHub Actions.
- [ ] Explain and implement the deployment flow for AWS SageMaker / S3 / EC2 and Google Vertex AI / Cloud Storage.
- [ ] Capture request metrics and structured logs; detect basic input drift.
- [ ] Track experiments and models with MLflow and understand the Databricks integration.
- [ ] Produce an auditable release with a model artifact, image tag, test results and runbook.

## Directory map

```text
05-month-ai-systems-mlops/
├── README.md
├── requirements.txt
├── requirements-mlflow.txt
├── requirements-grpc.txt
├── .env.example
├── Makefile
├── 01-fastapi-model-serving/
│   ├── README.md
│   ├── notes.md
│   ├── async_patterns.py
│   ├── grpc_server.py
│   ├── grpc_client.py
│   └── proto/inference.proto
├── 02-docker-containerization/
│   ├── README.md
│   ├── Dockerfile
│   └── compose.yaml
├── 03-kubernetes-ci-cd/
│   ├── README.md
│   ├── k8s/{configmap,deployment,service,hpa}.yaml
│   ├── .github/workflows/{ci,build-and-publish}.yml
│   └── github-workflows-root/{month5-ci,month5-build-and-publish}.yml
├── 04-cloud-aws-gcp/
│   ├── README.md
│   ├── aws/{README.md,deploy_sagemaker.py,requirements.txt}
│   └── gcp/{README.md,deploy_vertex.py,requirements.txt}
├── 05-monitoring-databricks/
│   ├── README.md
│   ├── drift.py
│   ├── mlflow_tracking.py
│   ├── prometheus/prometheus.yml
│   ├── grafana/datasources/prometheus.yml
│   ├── grafana/dashboards/{providers.yml,ml-api.json}
│   └── databricks/README.md
└── mini-project/containerized_ml_api/
    ├── README.md
    ├── Dockerfile                 # non-root local / Kubernetes / Vertex image
    ├── Dockerfile.sagemaker      # SageMaker-compatible port 8080 image
    ├── docker-entrypoint.sh
    ├── .dockerignore
    ├── requirements.txt
    ├── compose.yaml
    ├── train_model.py
    ├── load_test.py
    ├── ml_api/{__init__,app,config,schemas,model,metrics,logging_config}.py
    ├── tests/{conftest,test_api,test_drift}.py
    ├── artifacts/                 # generated model bundle
    └── outputs/                   # generated training report
```

## Architecture

```mermaid
flowchart LR
  A[Training data] --> B[Train / validate]
  B --> C[Versioned model artifact]
  C --> D[FastAPI inference service]
  D --> E[Docker image]
  E --> F[Kubernetes / Cloud]
  D --> G[Prometheus metrics]
  G --> H[Grafana dashboards]
  D --> I[Structured logs]
  B --> J[MLflow tracking / registry]
  F --> K[CI/CD release]
```

## Four-week pacing

| Week | Focus | Deliverable |
|---|---|---|
| 1 | FastAPI, REST, async inference, batching, model packaging | `/health`, `/ready`, `/predict`, `/predict/batch` and tests |
| 2 | Docker and Kubernetes | Reproducible image, Compose stack, Deployment, Service, HPA |
| 3 | CI/CD and cloud patterns | GitHub Actions workflows and AWS/GCP deployment runbooks |
| 4 | Monitoring, drift, MLflow / Databricks | Prometheus/Grafana, drift report, experiment tracking, release runbook |

## Quick start — local CPU workflow

From this directory:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt

cd mini-project/containerized_ml_api
python train_model.py
uvicorn ml_api.app:app --host 127.0.0.1 --port 8000
```

In another terminal:

```bash
curl http://127.0.0.1:8000/health/live
curl http://127.0.0.1:8000/health/ready
curl -X POST http://127.0.0.1:8000/v1/predict \\
  -H 'Content-Type: application/json' \\
  -d '{"monthly_fee":49.0,"tenure_months":8,"support_tickets":4,"sessions_per_month":3,"last_login_days_ago":27}'
```

Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

## Add GitHub Actions to your repository

GitHub automatically discovers workflow files only under the repository-root `.github/workflows/` folder. Copy `03-kubernetes-ci-cd/github-workflows-root/month5-ci.yml` and `month5-build-and-publish.yml` into your repository-root `.github/workflows/` directory. Matching copies are included at `ai-engineer-roadmap/.github/workflows/` in the generated workspace.

Optional: install `requirements-grpc.txt`, generate the protobuf stubs and run the gRPC service using the instructions in `01-fastapi-model-serving/README.md`.

## Test and quality gates

```bash
cd mini-project/containerized_ml_api
pytest -q
python train_model.py
```

From the Month 5 root, the `Makefile` exposes `make install`, `make train`, `make test`, `make api`, `make docker-build`, `make compose-up`, and `make k8s-validate` where the required local tools are installed. The Docker and Kubernetes commands require Docker Engine / Compose and `kubectl`; cloud deployment requires separate cloud SDKs and credentials.

## Mini-project: Containerized ML API

The mini-project trains a deterministic synthetic SaaS-churn classifier, saves the model and metadata as a versioned bundle, and serves predictions via FastAPI. This completes the Month 5 ML-serving path; the Month 4 RAG application remains a separate workload and can be integrated behind the same serving / observability standards later. It is designed to connect to your Month 1 / Month 2 churn case, but it does **not** silently assume those earlier folders are installed. To use the real cleaned dataset, replace the generator in `train_model.py` with the Month 2 dataset loader and keep the same feature contract.

### API contract

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health/live` | Process liveness |
| GET | `/health/ready` | Model loaded and ready |
| GET | `/metrics` | Prometheus exposition format |
| GET | `/v1/model` | Model name, version and feature schema |
| POST | `/v1/predict` | Single prediction |
| POST | `/v1/predict/batch` | Bounded batch inference (maximum 128 records) |

### Value engineering: why operationalization matters

A good model that cannot be served, observed or rolled back has limited business value. The service adds a stable API contract, health/readiness signals, a release image, traceable model version, request latency/error metrics and a drift signal. These allow an engineering team to detect service degradation before it becomes a customer-facing incident and to compare model changes using an explicit release process.

No ROI, uptime or latency improvement is claimed in advance. Measure a baseline load test and compare it with a later deployment using the same workload and hardware.

## Security and production caveats

- Treat `joblib` / pickle model artifacts as trusted code: only load artifacts from a controlled, verified source. Never commit credentials, API keys, cloud service-account JSON, production customer data or real secrets. Use GitHub Actions OIDC / workload identity where possible.
- The sample model is trained on synthetic data and is educational, not a production churn model.
- The local Docker Compose stack is for learning; before production add TLS termination, authentication/authorization, rate limiting, resource quotas, network policies, vulnerability scanning, secrets management, backups and an incident process.
- The Kubernetes manifests are templates. Replace the image placeholder and tune resources, probes, replicas and HPA metrics for your cluster. The included HPA requires a metrics API such as metrics-server.
- Cloud scripts are deliberately guarded and require account configuration. Deploying endpoints or compute may incur charges.
- `/metrics` is exposed without authentication for local Prometheus scraping. Restrict it to the monitoring network in production.

## Acceptance criteria

- [ ] Training creates `artifacts/model.joblib` and `outputs/training_report.json`.
- [ ] API returns a valid probability in `[0, 1]` and echoes model version.
- [ ] Invalid feature values return HTTP 422.
- [ ] Batch endpoint rejects batches larger than 128.
- [ ] Liveness and readiness differ: liveness tests process health; readiness requires a loaded model.
- [ ] Tests pass from a clean environment.
- [ ] Docker image runs as a non-root user and passes its health check.
- [ ] Kubernetes deployment includes probes and resource limits.
- [ ] CI runs tests; release workflow builds and publishes an immutable image tag.
- [ ] Monitoring exposes request count, latency and error count; drift code is tested.
- [ ] MLflow run logs parameters, metrics and model when the optional dependency is installed.

## Recommended references

- [FastAPI deployment](https://fastapi.tiangolo.com/deployment/) and [containers](https://fastapi.tiangolo.com/deployment/docker/).
- [GitHub Actions: build and test Python](https://docs.github.com/en/actions/tutorials/build-and-test-code/python).
- [Kubernetes Deployments](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/) and [Horizontal Pod Autoscaling](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/).
- [Amazon SageMaker model deployment](https://docs.aws.amazon.com/sagemaker/latest/dg/deploy-model.html).
- [Vertex AI model deployment](https://docs.cloud.google.com/gemini/platform/machine-learning/general/deployment).
- [MLflow Tracking](https://mlflow.org/docs/latest/ml/tracking/) and [Model Registry](https://mlflow.org/docs/latest/ml/model-registry/).
- [Databricks MLflow](https://docs.databricks.com/aws/en/mlflow/).

