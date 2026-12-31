"""Optional gRPC server for the Month 5 churn inference model.

Generate stubs first (see 01-fastapi-model-serving/README.md), then run this file.
"""
from __future__ import annotations
import os
import sys
import uuid
from concurrent import futures
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTO_DIR = HERE / "proto"
APP_DIR = HERE.parent / "mini-project" / "containerized_ml_api"
sys.path.insert(0, str(PROTO_DIR))
sys.path.insert(0, str(APP_DIR))

import grpc
import inference_pb2
import inference_pb2_grpc
from ml_api.model import ModelBundle, FEATURE_NAMES


def _features(message) -> dict:
    return {name: float(getattr(message, name)) for name in FEATURE_NAMES}


class ChurnInferenceService(inference_pb2_grpc.ChurnInferenceServicer):
    def __init__(self, bundle: ModelBundle):
        self.bundle = bundle

    def Predict(self, request, context):
        try:
            probability = float(self.bundle.predict_probabilities([_features(request.features)])[0])
            return inference_pb2.PredictionResponse(
                churn_probability=probability,
                churn_risk=probability >= self.bundle.threshold,
                model_version=self.bundle.model_version,
                request_id=str(uuid.uuid4()),
            )
        except Exception as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))

    def PredictBatch(self, request_iterator, context):
        # Bidirectional streaming: one prediction is emitted for each request message.
        for request in request_iterator:
            yield self.Predict(request, context)


def main() -> None:
    default_path = APP_DIR / "ml_api" / "artifacts" / "model.joblib"
    model_path = Path(os.getenv("MODEL_PATH", str(default_path)))
    bundle = ModelBundle.load(model_path)
    workers = int(os.getenv("GRPC_WORKERS", "8"))
    port = int(os.getenv("GRPC_PORT", "50051"))
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=workers))
    inference_pb2_grpc.add_ChurnInferenceServicer_to_server(ChurnInferenceService(bundle), server)
    server.add_insecure_port(f"[::]:{port}")
    server.start()
    print(f"gRPC inference server listening on :{port} (model {bundle.model_version})")
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        server.stop(grace=5).wait()


if __name__ == "__main__":
    main()
