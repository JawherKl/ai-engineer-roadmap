# 02 — Docker Containerization

The working Dockerfile and full Compose stack are in `../mini-project/containerized_ml_api/`. A dedicated `Dockerfile.sagemaker` there adapts the same model API to SageMaker custom-container requirements. The files here are a compact reference and point to the same runnable service.

## Concepts

- Image = immutable template; container = running process created from the image.
- Pin dependencies, run as a non-root user, use a small base image, avoid copying `.env` or local caches, and expose only the application port.
- Build once and promote the same image digest through staging and production.
- Use environment variables / secret managers for configuration; do not bake credentials into image layers.
- Compose is a local developer environment; Kubernetes / managed container services are deployment targets.

## Commands

```bash
cd mini-project/containerized_ml_api
python train_model.py
docker build -t ai-engineer-ml-api:local .
# SageMaker-specific variant (build from this same context):
docker build -f Dockerfile.sagemaker -t churn-api-sagemaker:1.0.0 .
docker run --rm -p 8000:8000 ai-engineer-ml-api:local
# or
docker compose up --build
```

The service listens on port 8000. Compose starts the API, Prometheus and Grafana. Open Grafana at `http://localhost:3000` (local demo credentials configured in compose; change them outside local learning).

## Debugging

```bash
docker ps
docker logs <container>
docker inspect <container>
docker exec -it <container> sh
```
