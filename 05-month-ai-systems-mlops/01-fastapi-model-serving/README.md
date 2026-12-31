# 01 — FastAPI Model Serving

This module turns an estimator into a stable service contract. The fully runnable example lives in `../mini-project/containerized_ml_api/` and is intentionally reused by Docker, Kubernetes, CI and monitoring rather than creating four unrelated implementations.

## Core concepts

- **REST:** resource-oriented HTTP API, JSON request/response, explicit status codes and schema validation.
- **Inference contract:** validate inputs, define feature order and units, return probability/class/model version and a request ID.
- **Async:** use `async def` for I/O concurrency. CPU-bound inference must not block the event loop; the sample moves it to Starlette's threadpool via `run_in_threadpool`.
- **Batching:** one request carries several independent records to reduce per-request overhead. This tutorial caps the batch at 128 to avoid unbounded memory and latency.
- **gRPC:** `proto/inference.proto`, `grpc_server.py` and `grpc_client.py` implement typed unary prediction and bidirectional streaming. Generated stubs are created with `grpcio-tools`; the optional dependency file keeps the default REST installation small.

## Run

```bash
cd mini-project/containerized_ml_api
python train_model.py
uvicorn ml_api.app:app --reload
```

Read `/docs`, `/health/live`, `/health/ready`, `/v1/model`, `/v1/predict`, `/v1/predict/batch` and `/metrics`.

## Run the optional gRPC server

From the Month 5 root, train the artifact and install the optional dependency:

```bash
python mini-project/containerized_ml_api/train_model.py
pip install -r requirements-grpc.txt
```

Generate the Python protobuf stubs once:

```bash
cd 01-fastapi-model-serving/proto
python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. inference.proto
cd ..
```

Start the server in **Terminal A** (from `05-month-ai-systems-mlops/`):

```bash
python 01-fastapi-model-serving/grpc_server.py
```

Run the client in **Terminal B** (also from the Month 5 root):

```bash
python 01-fastapi-model-serving/grpc_client.py
```

The server loads the same model artifact as the REST API and listens on `GRPC_PORT` (default `50051`). The protobuf service provides `Predict` and streaming `PredictBatch`. The server uses an insecure local channel for the learning example; add TLS, authentication and authorization before using it outside a trusted development network.

## Production checklist

Authentication; authorization; TLS; request limits; rate limits; timeouts; structured logs; trace propagation; readiness/liveness separation; graceful shutdown; model version pinning; rollback; and load testing.
