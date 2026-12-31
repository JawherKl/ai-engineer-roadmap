"""Small local gRPC client demonstrating unary and streaming inference."""
from __future__ import annotations
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "proto"))
import grpc
import inference_pb2
import inference_pb2_grpc

def make_request(fee: float, tenure: int, tickets: int, sessions: float, inactive_days: int):
    return inference_pb2.PredictionRequest(features=inference_pb2.CustomerFeatures(
        monthly_fee=fee, tenure_months=tenure, support_tickets=tickets,
        sessions_per_month=sessions, last_login_days_ago=inactive_days,
    ))

def main() -> None:
    with grpc.insecure_channel("localhost:50051") as channel:
        stub = inference_pb2_grpc.ChurnInferenceStub(channel)
        first = make_request(49, 8, 4, 3, 27)
        print("Unary:", stub.Predict(first))
        stream = [first, make_request(79, 24, 0, 20, 2)]
        print("Streaming:")
        for result in stub.PredictBatch(iter(stream)):
            print(result)

if __name__ == "__main__":
    main()
