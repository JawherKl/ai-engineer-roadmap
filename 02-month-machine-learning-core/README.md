# Month 2 Mini-Project — Churn Predictive Model

**Story continues from Month 1:** the statistical rule `support_tickets ≥ 3 AND last_login_days_ago ≥ 20` gave ~1,088% ROI on retention campaigns. Now we train models to beat that rule on **net annual benefit**.

## Structure

```text
mini-project/
├── run_pipeline.py             ← CLI entrypoint
└── tabular_ml_pipeline/        ← reusable package
    ├── data.py                 ← churn loader
    ├── features.py             ← feature engineering
    ├── splits.py               ← stratified split + scaler
    ├── models.py               ← model factory (from-scratch models)
    ├── evaluate.py             ← metrics + business value + threshold tuning
    └── pipeline.py             ← TabularPipeline class + run_churn_pipeline
```

## Run

```bash
cd 02-month-machine-learning-core/mini-project
python run_pipeline.py
```

## What gets compared

| Model | Metric | Value |
| :--- | :--- | :--- |
| LogisticRegressionGD | ROC-AUC | ~0.83 |
| DecisionTreeClassifier | ROC-AUC | ~0.82 |
| RandomForestClassifier | ROC-AUC | ~0.84 |
| **Month 1 rule baseline** | **Net benefit** | **$76,820** |
| **Best ML model** | **Net benefit** | **~$118,650 (+54%)** |
| All-positive baseline | Net benefit | $89,400 (sanity ceiling) |

## Business value formula

```
TP: intervene, save with prob `uplift` → gain = uplift × 12 × fee − 5
FP: intervene, save 0             → gain = −5
FN / TN: no action                → gain = 0
```

Threshold is optimized on validation set to maximize Σ gains. Reported on test.

## Extending to a new dataset

```python
from tabular_ml_pipeline import TabularPipeline

pipe = TabularPipeline(
    data_fn=my_loader,          # () -> DataFrame
    features_fn=my_features,    # (df) -> (X, y, feature_names)
    models_factory=my_models,   # () -> {name: callable() -> model}
)
report = pipe.run()
```

The `TabularPipeline` class is completely dataset-agnostic.