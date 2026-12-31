from __future__ import annotations
import logging, time, uuid
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.concurrency import run_in_threadpool
from .config import APP_NAME, MODEL_PATH, MAX_BATCH_SIZE
from .logging_config import configure_logging
from .metrics import REQUESTS, ERRORS, LATENCY, PREDICTIONS, MODEL_READY
from .model import ModelBundle, ModelNotReady, MODEL_NAME
from .schemas import CustomerFeatures, PredictionResponse, BatchPredictionRequest, BatchPredictionResponse
from pydantic import ValidationError

configure_logging()
logger = logging.getLogger(APP_NAME)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Resolve a relative path from the application working directory.
    path = MODEL_PATH if MODEL_PATH.is_absolute() else Path.cwd() / MODEL_PATH
    try:
        app.state.bundle = ModelBundle.load(path)
        MODEL_READY.set(1)
        logger.info("model_loaded", extra={"model_version": app.state.bundle.model_version})
    except ModelNotReady as exc:
        app.state.bundle = None
        MODEL_READY.set(0)
        logger.error(str(exc))
    yield
    MODEL_READY.set(0)

app = FastAPI(title=APP_NAME, version="1.0.0", lifespan=lifespan)

@app.middleware("http")
async def observe_requests(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
    request.state.request_id = request_id
    start = time.perf_counter()
    status = 500
    route = request.url.path
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["x-request-id"] = request_id
        return response
    except Exception:
        logger.exception("unhandled_request_error", extra={"request_id": request_id, "route": route})
        raise
    finally:
        elapsed = time.perf_counter() - start
        # Collapse path parameters so metric cardinality remains bounded.
        metric_route = route if route in {"/health/live", "/health/ready", "/metrics", "/v1/predict", "/v1/predict/batch", "/v1/model"} else "other"
        REQUESTS.labels(request.method, metric_route, str(status)).inc()
        LATENCY.labels(request.method, metric_route).observe(elapsed)
        if status >= 400:
            ERRORS.labels(metric_route, str(status)).inc()
        logger.info("http_request", extra={"request_id": request_id, "route": metric_route,
                                           "status_code": status, "latency_ms": round(elapsed * 1000, 3)})

def _bundle(request: Request) -> ModelBundle:
    bundle = getattr(request.app.state, "bundle", None)
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model is not ready")
    return bundle

def _as_dict(record: CustomerFeatures) -> dict:
    return record.model_dump()

async def _predict_records(request: Request, records: list[CustomerFeatures]) -> list[PredictionResponse]:
    bundle = _bundle(request)
    start = time.perf_counter()
    probabilities = await run_in_threadpool(bundle.predict_probabilities, [_as_dict(r) for r in records])
    duration_ms = (time.perf_counter() - start) * 1000
    outputs = []
    # Per-record latency is an amortized estimate for batched inference.
    each_ms = duration_ms / max(1, len(records))
    for probability in probabilities:
        p = float(probability)
        prediction = int(p >= bundle.threshold)
        PREDICTIONS.labels(bundle.model_version, str(prediction)).inc()
        outputs.append(PredictionResponse(
            prediction=prediction, probability=round(p, 6), threshold=bundle.threshold,
            model_name=MODEL_NAME, model_version=bundle.model_version,
            request_id=request.state.request_id, latency_ms=round(each_ms, 3),
        ))
    return outputs

@app.get("/health/live")
async def liveness():
    return {"status": "alive"}

@app.get("/health/ready")
async def readiness(request: Request):
    bundle = getattr(request.app.state, "bundle", None)
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return {"status": "ready", "model_version": bundle.model_version}

@app.get("/v1/model")
async def model_info(request: Request):
    bundle = _bundle(request)
    from .model import FEATURE_NAMES
    return {"model_name": MODEL_NAME, "model_version": bundle.model_version,
            "features": FEATURE_NAMES, "threshold": bundle.threshold}

@app.post("/v1/predict", response_model=PredictionResponse)
async def predict(record: CustomerFeatures, request: Request):
    return (await _predict_records(request, [record]))[0]

@app.post("/v1/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(payload: BatchPredictionRequest, request: Request):
    if not payload.records:
        raise HTTPException(status_code=422, detail="records must not be empty")
    if len(payload.records) > MAX_BATCH_SIZE:
        raise HTTPException(status_code=413, detail=f"batch exceeds maximum size of {MAX_BATCH_SIZE}")
    outputs = await _predict_records(request, payload.records)
    return BatchPredictionResponse(predictions=outputs, count=len(outputs),
                                   model_version=_bundle(request).model_version)

@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# Cloud custom-container adapters. These translate provider request envelopes to the
# same validated internal prediction contract used by /v1/predict.
def _platform_instances(payload):
    if isinstance(payload, list):
        instances = payload
    elif isinstance(payload, dict):
        instances = payload.get("instances")
    else:
        instances = None
    if not isinstance(instances, list) or not instances:
        raise HTTPException(status_code=422, detail="Expected a non-empty instances array")
    if len(instances) > MAX_BATCH_SIZE:
        raise HTTPException(status_code=413, detail=f"batch exceeds maximum size of {MAX_BATCH_SIZE}")
    try:
        return [CustomerFeatures.model_validate(item) for item in instances]
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors()) from exc

@app.get("/health")
async def vertex_health(request: Request):
    # Vertex AI custom-container healthRoute can be set to /health.
    return await readiness(request)

@app.get("/ping")
async def sagemaker_ping(request: Request):
    # SageMaker AI hosting checks GET /ping on port 8080.
    _bundle(request)
    return Response(status_code=200)

async def _provider_prediction(payload, request: Request):
    records = _platform_instances(payload)
    results = await _predict_records(request, records)
    return {"predictions": [
        {"prediction": item.prediction, "probability": item.probability,
         "model_version": item.model_version}
        for item in results
    ]}

@app.post("/predict")
async def vertex_predict(request: Request):
    # Vertex AI custom-container predictRoute; request uses {"instances": [...]}
    try:
        payload = await request.json()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Request body must be valid JSON") from exc
    return await _provider_prediction(payload, request)

@app.post("/invocations")
async def sagemaker_invocations(request: Request):
    # SageMaker AI hosting invocation route; accepts the same JSON instances envelope.
    try:
        payload = await request.json()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Request body must be valid JSON") from exc
    return await _provider_prediction(payload, request)
