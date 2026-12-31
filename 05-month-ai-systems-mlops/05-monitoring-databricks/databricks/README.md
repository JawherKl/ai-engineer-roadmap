# Databricks + MLflow workflow

Databricks provides a managed MLflow experience for experiment tracking, model evaluation, registry and serving. The open-source script in this project is portable MLflow and runs against a local or remote tracking server. In a Databricks workspace, set the experiment path and use the workspace-supported auth configuration; for governed cross-workspace model lifecycle, use Unity Catalog Model Registry when enabled.

Typical workflow:

1. Store training data and artifacts in governed cloud storage / Unity Catalog volumes.
2. Run the training job on a Databricks cluster or job compute.
3. Log parameters, metrics, training report and model to the MLflow experiment.
4. Compare runs and validate model quality; register an approved candidate in the governed model registry.
5. Assign an approved alias / deployment workflow, serve the model and monitor request and model-quality signals.

For the included local trainer, install `requirements-mlflow.txt` and run `python train_model.py --mlflow`. For a Databricks workspace, configure `MLFLOW_TRACKING_URI` or let the workspace environment supply it. Use supported Databricks authentication and do not paste a personal access token into notebooks or source files.

Open-source MLflow and Databricks-managed MLflow share core tracking concepts but the registry / governance capabilities and permissions differ. Review the workspace documentation before choosing a registry URI.


## Registering an approved model

After a run has been evaluated and approved, the MLflow Model Registry can version it. A typical open-source MLflow pattern is:

```python
import mlflow
model_uri = f"runs:/{run_id}/churn-model"
registered = mlflow.register_model(model_uri, "saas-churn-risk")
print(registered.name, registered.version)
```

For Databricks Unity Catalog, use a three-level registered name such as `catalog.schema.saas_churn_risk` and configure the workspace's supported registry URI / permissions. Do not register every experiment automatically; promote only reviewed candidates.
