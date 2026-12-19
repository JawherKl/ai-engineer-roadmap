"""tabular_ml_pipeline — Month 2 mini-project package."""
from . import _paths  # noqa: F401  (registers sys.path)
from .data import load_churn_data
from .features import engineer_features
from .splits import stratified_three_way_split
from .models import build_models
from .evaluate import evaluate_model, threshold_sweep, intervention_value
from .pipeline import TabularPipeline, run_churn_pipeline

__all__ = [
    "load_churn_data",
    "engineer_features",
    "stratified_three_way_split",
    "build_models",
    "evaluate_model",
    "threshold_sweep",
    "intervention_value",
    "TabularPipeline",
    "run_churn_pipeline",
]