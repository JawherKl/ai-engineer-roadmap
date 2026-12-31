FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_ENV=container \
    MODEL_PATH=/app/ml_api/artifacts/model.joblib
WORKDIR /app
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY ml_api ./ml_api
COPY train_model.py ./train_model.py
COPY docker-entrypoint.sh /app/docker-entrypoint.sh
RUN python train_model.py --output-dir /app \
    && chmod 755 /app/docker-entrypoint.sh \
    && groupadd --system --gid 10001 appgroup \
    && useradd --system --uid 10001 --gid appgroup --home-dir /app appuser \
    && chown -R appuser:appgroup /app
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=2)"
ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD ["uvicorn", "ml_api.app:app", "--host", "0.0.0.0", "--port", "8000"]
