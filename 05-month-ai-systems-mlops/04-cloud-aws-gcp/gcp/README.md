# Google Cloud deployment patterns

## Service selection

- **Cloud Storage:** immutable / versioned model artifacts and training outputs.
- **Artifact Registry:** container image storage.
- **Vertex AI Model Registry:** managed model metadata and versions.
- **Vertex AI Endpoints:** online prediction endpoints; batch prediction is a separate workload.
- **Cloud Logging / Monitoring:** logs, metrics, dashboards and alerts.
- **IAM + Workload Identity Federation:** least privilege and short-lived credentials.

## Build and publish the Vertex image

Build the normal non-root image and push it to a regional Artifact Registry repository. The repository region must match the Vertex AI model location.

```bash
cd ../../mini-project/containerized_ml_api
gcloud auth configure-docker <region>-docker.pkg.dev
docker build -t <region>-docker.pkg.dev/<project>/<repo>/containerized-ml-api:1.0.0 .
docker push <region>-docker.pkg.dev/<project>/<repo>/containerized-ml-api:1.0.0

cd ../../04-cloud-aws-gcp/gcp
pip install -r requirements.txt
python deploy_vertex.py \
  --project <project> --region <region> \
  --display-name churn-risk-api \
  --image-uri <region>-docker.pkg.dev/<project>/<repo>/containerized-ml-api:1.0.0
# Review dry-run output, then add --execute after confirming IAM and cost.
```

## Vertex AI deployment lifecycle

1. Build and push the custom serving image to Artifact Registry. This example packages its model artifact inside the image; a different design can load versioned artifacts from Cloud Storage at startup.
2. Upload/register the model with an explicit serving container, health route and prediction route.
4. Deploy a model version to an endpoint with an appropriate machine type and scaling configuration.
5. Test predictions, monitor latency / errors / resource utilization and review logs.
6. Route traffic between model deployments where appropriate and retain rollback metadata.

`deploy_vertex.py` performs a guarded model upload and endpoint deployment. The API implements Vertex-compatible custom routes: `GET /health` and `POST /predict` with `{"instances": [...]}` requests and `{"predictions": [...]}` responses. The script registers these paths and port 8000 with the Vertex AI SDK. The default mode prints the planned setup; `--execute` creates the model resource and deploys it to an endpoint. Choose machine type and replica limits from measured load and cost constraints.

For a simple VM deployment, use Compute Engine with the Docker image, service account, managed instance group and load balancer; prefer Vertex AI when managed model lifecycle and inference controls are useful.


## Cost and cleanup

Vertex AI endpoints can incur ongoing compute charges. After testing, undeploy the model and delete the endpoint and registered model when no longer needed. Verify the exact resource names in your workspace before deletion.
