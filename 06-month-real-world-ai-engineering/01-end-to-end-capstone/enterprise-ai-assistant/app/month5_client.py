from __future__ import annotations
import json, urllib.request, urllib.error

class Month5ServiceError(RuntimeError):
    pass

class Month5ModelClient:
    """Small client for Month 5 POST /v1/predict; never fabricates a score."""
    def __init__(self, base_url: str | None, timeout_seconds: float = 2.0):
        self.base_url = (base_url or "").rstrip("/")
        self.timeout_seconds = timeout_seconds

    def predict(self, features: dict) -> dict:
        if not self.base_url:
            raise Month5ServiceError("Month 5 model service is not configured")
        payload = json.dumps(features).encode("utf-8")
        request = urllib.request.Request(self.base_url + "/v1/predict", data=payload,
                                         headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                data = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            raise Month5ServiceError(f"Month 5 service unavailable or returned invalid JSON: {exc}") from exc
        if not isinstance(data, dict) or "probability" not in data or "prediction" not in data:
            raise Month5ServiceError("Month 5 service response is missing prediction fields")
        probability = float(data["probability"])
        if not 0 <= probability <= 1:
            raise Month5ServiceError("Month 5 probability is outside [0, 1]")
        return {"prediction": int(data["prediction"]), "probability": probability,
                "model_version": data.get("model_version", "unknown")}
