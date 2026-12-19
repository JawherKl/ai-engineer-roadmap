# `tabular_ml_pipeline` — Reusable Tabular ML Mini-Project

A production-style package that takes the churn dataset from Month 1, trains
three models (logistic, decision tree, random forest), optimizes decision
thresholds for a business cost function, and emits a quantified value report.

## What's inside

| Module | Responsibility |
| :--- | :--- |
| `data.py` | Load churn data (regenerates from Month 1 if missing) |
| `features.py` | One-hot plan, engagement score, support intensity, etc. |
| `splits.py` | Stratified 60/20/20 split + scaler fit on train only |
| `models.py` | Model factory returning from-scratch estimators |
| `evaluate.py` | Metrics + business value + threshold optimization |
| `pipeline.py` | `TabularPipeline` class + `run_churn_pipeline()` CLI |

## What it produces

Running the pipeline yields `outputs/month2_value_report.json`, containing:

```json
{
  "best_model": "random_forest",
  "uplift_vs_month1_rule_net_benefit": 41830.0,
  "results": {
    "random_forest": {
      "roc_auc": 0.845, "precision": 0.628, "recall": 0.712,
      "business_value": {
        "net_annual_benefit": 118650.0,
        "roi_pct": 2450.0
      }
    },
    "month1_rule_baseline": { "...": "..." }
  }
}
```

## Extending to your own dataset

Swap `data.py` + `features.py` for your own, keep `splits.py` + `models.py`
+ `evaluate.py` unchanged. The `TabularPipeline` class is dataset-agnostic.