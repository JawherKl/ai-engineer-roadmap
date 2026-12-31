"""Guarded SageMaker endpoint creation for the Dockerfile.sagemaker image."""
from __future__ import annotations
import argparse

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--execution-role-arn", required=True)
    parser.add_argument("--image-uri", required=True, help="ECR image built from Dockerfile.sagemaker")
    parser.add_argument("--model-data-url", help="Optional s3://bucket/model.tar.gz containing model.joblib")
    parser.add_argument("--endpoint-config", required=True)
    parser.add_argument("--endpoint-name", required=True)
    parser.add_argument("--instance-type", default="ml.m5.large")
    parser.add_argument("--wait", action="store_true", help="Wait for endpoint InService (billable)")
    parser.add_argument("--execute", action="store_true", help="Without this, print intended actions only")
    args = parser.parse_args()
    model_path = "/opt/ml/model/model.joblib" if args.model_data_url else "/app/ml_api/artifacts/model.joblib"
    plan = {"model": args.model_name, "image": args.image_uri, "model_data": args.model_data_url,
            "model_path_inside_container": model_path, "endpoint_config": args.endpoint_config,
            "endpoint": args.endpoint_name, "instance_type": args.instance_type}
    print("Planned SageMaker resources:", plan)
    if not args.execute:
        print("Dry run only. Check ECR access, IAM, endpoint price and cleanup before --execute.")
        return
    import boto3
    sm = boto3.client("sagemaker", region_name=args.region)
    container = {"Image": args.image_uri, "Environment": {"MODEL_PATH": model_path}}
    if args.model_data_url:
        container["ModelDataUrl"] = args.model_data_url
    sm.create_model(ModelName=args.model_name, ExecutionRoleArn=args.execution_role_arn,
                    PrimaryContainer=container)
    sm.create_endpoint_config(
        EndpointConfigName=args.endpoint_config,
        ProductionVariants=[{"VariantName": "AllTraffic", "ModelName": args.model_name,
                             "InitialInstanceCount": 1, "InstanceType": args.instance_type,
                             "InitialVariantWeight": 1.0}],
    )
    sm.create_endpoint(EndpointName=args.endpoint_name, EndpointConfigName=args.endpoint_config)
    print("Endpoint creation requested.")
    if args.wait:
        sm.get_waiter("endpoint_in_service").wait(EndpointName=args.endpoint_name)
        print("Endpoint is InService.")

if __name__ == "__main__":
    main()
