import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from ml_api.model import ModelBundle
from ml_api.app import app
from train_model import train

@pytest.fixture(scope="session", autouse=True)
def trained_model():
    train(BASE)
    return BASE / "ml_api" / "artifacts" / "model.joblib"

@pytest.fixture
def client(trained_model):
    app.state.bundle = ModelBundle.load(trained_model)
    with TestClient(app) as test_client:
        app.state.bundle = ModelBundle.load(trained_model)
        yield test_client
