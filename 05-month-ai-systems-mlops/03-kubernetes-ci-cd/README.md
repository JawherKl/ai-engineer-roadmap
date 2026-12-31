# 03 — Kubernetes & CI/CD

## Kubernetes resources

The `k8s/` directory includes a ConfigMap, Deployment, ClusterIP Service and HorizontalPodAutoscaler. The Deployment uses readiness/liveness probes, a non-root security context, resource requests/limits and an immutable image placeholder.

Before applying, edit `deployment.yaml` and replace `ghcr.io/OWNER/REPO/containerized-ml-api:CHANGE_ME` with the published image. Build and publish through the GitHub Actions workflow first.

```bash
kubectl apply --dry-run=client -f k8s/
kubectl apply -f k8s/
kubectl rollout status deployment/containerized-ml-api -n ai-systems
kubectl get pods,svc,hpa -n ai-systems
kubectl port-forward svc/containerized-ml-api 8000:80 -n ai-systems
```

> **GitHub workflow location:** GitHub only discovers workflows under the repository-root `.github/workflows/`. Copy `month5-ci.yml` and `month5-build-and-publish.yml` from `github-workflows-root/` into that root folder. The generated `ai-engineer-roadmap/.github/workflows/` location already contains these copies.

## CI/CD flow

- `ci.yml`: pull requests and pushes run compile checks, tests, lint and config validation.
- `build-and-publish.yml`: tag/release builds and pushes a container image to GHCR using the repository's `GITHUB_TOKEN`.
- Deployment to a real cluster is an explicit, separately configured step. The HPA also requires a metrics API (commonly metrics-server) and meaningful resource requests. Add a protected GitHub Environment and OIDC credentials / cluster access before enabling it; do not store long-lived kubeconfig in plain repository variables.

## Rollback

```bash
kubectl rollout history deployment/containerized-ml-api -n ai-systems
kubectl rollout undo deployment/containerized-ml-api -n ai-systems
```

An image tag should be immutable (commit SHA or release version). Record the model version and image digest in the release notes.
