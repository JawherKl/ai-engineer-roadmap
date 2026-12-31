from ml_api.model import FEATURE_NAMES

SAMPLE = {"monthly_fee": 49.0, "tenure_months": 8, "support_tickets": 4,
          "sessions_per_month": 3.0, "last_login_days_ago": 27}

def test_health_and_model(client):
    assert client.get("/health/live").status_code == 200
    ready = client.get("/health/ready")
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"
    model = client.get("/v1/model").json()
    assert model["features"] == FEATURE_NAMES

def test_single_prediction_contract(client):
    response = client.post("/v1/predict", json=SAMPLE)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in (0, 1)
    assert 0 <= body["probability"] <= 1
    assert body["model_version"] == "1.0.0"
    assert body["request_id"]
    assert response.headers["x-request-id"] == body["request_id"]

def test_invalid_feature_is_rejected(client):
    invalid = {**SAMPLE, "monthly_fee": -1}
    assert client.post("/v1/predict", json=invalid).status_code == 422

def test_unknown_feature_is_rejected(client):
    assert client.post("/v1/predict", json={**SAMPLE, "email": "a@b.com"}).status_code == 422

def test_batch_prediction(client):
    response = client.post("/v1/predict/batch", json={"records": [SAMPLE, SAMPLE]})
    assert response.status_code == 200
    assert response.json()["count"] == 2
    assert len(response.json()["predictions"]) == 2

def test_batch_limit(client):
    from ml_api.config import MAX_BATCH_SIZE
    response = client.post("/v1/predict/batch", json={"records": [SAMPLE] * (MAX_BATCH_SIZE + 1)})
    assert response.status_code == 413

def test_metrics_endpoint(client):
    client.post("/v1/predict", json=SAMPLE)
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "ml_api_requests_total" in response.text


def test_sagemaker_routes(client):
    assert client.get("/ping").status_code == 200
    response = client.post("/invocations", json={"instances": [SAMPLE]})
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 1

def test_vertex_routes(client):
    assert client.get("/health").status_code == 200
    response = client.post("/predict", json={"instances": [SAMPLE]})
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 1
