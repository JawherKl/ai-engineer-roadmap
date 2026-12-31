# 04 — Cloud: AWS and GCP

This module documents the portable model artifact / container pattern and gives opt-in deployment scripts for both managed services. The application exposes provider-specific inference adapters for SageMaker and Vertex AI. Cloud deployments are intentionally opt-in: they require your own cloud account, permissions, region and budget. Nothing in local tests creates paid resources.

## Common deployment contract

1. Train and validate model; save model artifact + schema + metrics + version.
2. Store artifacts in durable object storage with access controls and lifecycle policies.
3. Build a container image and push it to a private registry.
4. Create a managed model / endpoint or deploy the image to compute / Kubernetes.
5. Configure scaling, health checks, logging, metrics, alerts and rollback.
6. Use least-privilege IAM and short-lived workload identity instead of committed keys.

See `aws/README.md` and `gcp/README.md` for the respective paths.
