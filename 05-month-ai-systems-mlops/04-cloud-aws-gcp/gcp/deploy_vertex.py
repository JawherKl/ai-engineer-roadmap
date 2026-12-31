"""Guarded Vertex AI custom-container model upload and endpoint deployment."""
from __future__ import annotations
import argparse

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--region", required=True)
    parser.add_argument("--display-name", required=True)
    parser.add_argument("--image-uri", required=True, help="Artifact Registry image built from Dockerfile")
    parser.add_argument("--machine-type", default="n1-standard-2")
    parser.add_argument("--min-replicas", type=int, default=1)
    parser.add_argument("--max-replicas", type=int, default=1)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    print({"project": args.project, "region": args.region, "name": args.display_name,
           "image": args.image_uri, "machine_type": args.machine_type,
           "min_replicas": args.min_replicas, "max_replicas": args.max_replicas,
           "health_route": "/health", "predict_route": "/predict", "port": 8000})
    if not args.execute:
        print("Dry run only. Check Artifact Registry access, IAM, quotas and endpoint cost before --execute.")
        return
    from google.cloud import aiplatform
    aiplatform.init(project=args.project, location=args.region)
    model = aiplatform.Model.upload(
        display_name=args.display_name,
        serving_container_image_uri=args.image_uri,
        serving_container_health_route="/health",
        serving_container_predict_route="/predict",
        serving_container_ports=[8000],
        serving_container_environment_variables={
            "MODEL_PATH": "/app/ml_api/artifacts/model.joblib", "PORT": "8000"
        },
        sync=True,
    )
    print(f"Model uploaded: {model.resource_name}")
    endpoint = model.deploy(
        deployed_model_display_name=args.display_name,
        machine_type=args.machine_type,
        min_replica_count=args.min_replicas,
        max_replica_count=args.max_replicas,
        traffic_percentage=100,
        sync=True,
    )
    print(f"Model deployed to endpoint: {endpoint.resource_name}")

if __name__ == "__main__":
    main()
