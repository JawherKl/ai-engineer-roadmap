# AWS deployment patterns

## Service selection

- **S3:** versioned model artifacts, datasets and evaluation outputs.
- **ECR:** OCI images for custom inference containers.
- **SageMaker AI:** managed model hosting and real-time / serverless / batch inference options.
- **EC2:** more control, but you operate patching, scaling, deployment and health management.
- **CloudWatch:** application logs, endpoint metrics, alarms and dashboards.
- **IAM:** role-based, least-privilege access; prefer GitHub OIDC federation for CI jobs.

## Build and publish the SageMaker image

From `mini-project/containerized_ml_api/`, generate the model artifact and build the SageMaker-specific image. The Dockerfile also trains a deterministic demo model during image build, so the local training step is useful for inspecting the artifact but is not required for the image build:

```bash
python train_model.py
docker build -f Dockerfile.sagemaker -t churn-api-sagemaker:1.0.0 .
# Set these values for your AWS account / region.
AWS_ACCOUNT_ID=<account-id>
AWS_REGION=<region>
ECR_REPOSITORY=churn-api-sagemaker
aws ecr create-repository --repository-name "$ECR_REPOSITORY" --region "$AWS_REGION"
aws ecr get-login-password --region "$AWS_REGION" | docker login \
  --username AWS --password-stdin "$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com"
docker tag churn-api-sagemaker:1.0.0 \
  "$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/$ECR_REPOSITORY:1.0.0"
docker push "$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/$ECR_REPOSITORY:1.0.0"
```

From `04-cloud-aws-gcp/aws/`, install the optional AWS SDK dependency (`pip install -r requirements.txt`). The deployment script expects an ECR image URI. It can use the model artifact baked into the image, or an optional S3 `model.tar.gz` containing `model.joblib` at the archive root. From this `aws/` directory, install the SDK and run the deployment script in dry-run mode first:

```bash
pip install -r requirements.txt
python deploy_sagemaker.py --region <region> --model-name churn-risk \
  --execution-role-arn <role-arn> \
  --image-uri <account>.dkr.ecr.<region>.amazonaws.com/churn-api-sagemaker:1.0.0 \
  --endpoint-config churn-risk-config --endpoint-name churn-risk-endpoint
# Add --execute only after reviewing the plan; add --wait to wait for InService.
```

## SageMaker endpoint lifecycle

1. Build and push an inference image to ECR; optionally upload a `model.tar.gz` artifact to S3.
2. Create a SageMaker Model referencing the image and optional artifact.
4. Create an endpoint configuration (instance / serverless configuration and production variants).
5. Create the endpoint and wait for `InService`.
6. Invoke with an authenticated SDK/CLI call; monitor latency, errors, invocation count and instance utilization.
7. Update endpoint configuration to roll forward or roll back.

`deploy_sagemaker.py` creates a model, endpoint configuration and endpoint when `--execute` is passed; without the flag it only prints the plan. The service now implements the required `GET /ping` and `POST /invocations` routes. Build the dedicated `Dockerfile.sagemaker` variant: it listens on port 8080 and runs as root, matching the SageMaker custom-container requirements. Keep the normal Kubernetes / local image non-root. Configure credentials through an AWS profile or workload identity. Delete endpoints when finished to avoid ongoing charges.

## EC2 alternative

Deploy the same Docker image to EC2 behind an ALB, ideally through an autoscaling group. Add TLS, instance profile, SSM, CloudWatch agent, health checks, immutable deployment and an explicit rollback strategy. Do not SSH with a shared private key as the normal deployment process.


## Cost and cleanup

Managed endpoints can continue charging while they are deployed. After testing, delete the endpoint, then the endpoint configuration and model:

```bash
aws sagemaker delete-endpoint --endpoint-name <endpoint> --region <region>
aws sagemaker delete-endpoint-config --endpoint-config-name <config> --region <region>
aws sagemaker delete-model --model-name <model> --region <region>
```
