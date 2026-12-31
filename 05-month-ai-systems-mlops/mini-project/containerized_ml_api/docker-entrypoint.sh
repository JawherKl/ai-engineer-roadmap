#!/bin/sh
set -eu
if [ "${1:-}" = "serve" ]; then
  export MODEL_PATH="${MODEL_PATH:-/app/ml_api/artifacts/model.joblib}"
  exec uvicorn ml_api.app:app --host 0.0.0.0 --port 8080
fi
exec "$@"
