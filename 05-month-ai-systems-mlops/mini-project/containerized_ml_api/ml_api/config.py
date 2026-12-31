from __future__ import annotations
import os
from pathlib import Path

APP_NAME = os.getenv("APP_NAME", "containerized-ml-api")
APP_ENV = os.getenv("APP_ENV", "local")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "128"))
MODEL_PATH = Path(os.getenv("MODEL_PATH", "ml_api/artifacts/model.joblib"))
