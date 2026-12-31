# Month 3 Mini-Project — PyTorch Churn Modelling

## Business question

Can neural models improve the Month 2 churn-risk ranking and the retention campaign's expected net annual benefit?

This mini-project carries forward the exact business-value definition from the earlier months:

- A predicted-positive customer receives a retention intervention costing **$5**.
- For a true churner who is contacted, the intervention is assumed to prevent churn with probability **0.25**.
- Expected saved annual revenue for a true positive is `0.25 × 12 × monthly_fee`.
- Every contacted customer incurs the campaign cost, including false positives.

\[
\text{Net benefit} = 0.25 \times 12 \times \sum_{i\in TP} \text{monthly\_fee}_i - 5 \times N_{\text{intervened}}.
\]

ROI is `net benefit / campaign cost × 100`. This is an **expected value under the Month 2 assumptions**, not observed cash savings.

The image-classifier deliverable has a dedicated roadmap-compatible entrypoint at `image_classifier_pytorch/run.py`; its canonical implementation remains in `03-cnns-vision/`.

The threshold is selected on the validation partition to maximize this net benefit. Metrics and business value are then reported on the untouched test partition.

## Models compared

| Model | Input | Purpose |
|---|---|---|
| Month 1 rule | `support_tickets >= 3 AND last_login_days_ago >= 20` | Original heuristic baseline |
| Month 2 Random Forest | Canonical 11 Month 2 features | Tree-ensemble reference; uses the Month 2 from-scratch implementation when available, otherwise a matching scikit-learn mirror |
| Month 3 MLP | Same 11 features, standardized on train only | Tests representation learning on structured data |
| Month 3 LSTM | 12 monthly steps × 3 signals | Demonstrates recurrent learning over a simulated customer history |

The LSTM history is **simulated** from the existing aggregate Month 2 columns (monthly sessions, last-login recency and support tickets). It is not an actual event log. Do not interpret an LSTM uplift on this synthetic proxy as evidence of production value. Replace the sequence builder with real timestamped observations before making that claim.

## Structure

```text
mini-project/
├── README.md
├── image_classifier_pytorch/
│   ├── README.md
│   └── run.py
├── run_pipeline.py
├── predict.py
└── pytorch_churn_pipeline/
    ├── __init__.py
    ├── data.py       # load Month 1 cleaned data (or regenerate with Month 1 code)
    ├── features.py   # Month 2 canonical feature order
    ├── splits.py     # stratified 60/20/20 indices + train-only scaling
    ├── models.py     # MLP and LSTM construction
    ├── evaluate.py   # threshold sweep, classification metrics and business value
    └── pipeline.py   # RF/MLP/LSTM orchestration and report generation
```

## Run

From the Month 3 directory:

```bash
python mini-project/run_pipeline.py --epochs 15 --batch-size 64 --seed 42
```

The loader first reads `01-month-core-foundations/mini-project/outputs/clean_churn_data.csv`. If it is absent, the loader attempts to run Month 1's `generate_churn_data(n=5000, seed=42)` and `clean_data(...)` functions. The raw table must contain the Month 2 churn schema: `monthly_fee`, `tenure_months`, `support_tickets`, `sessions_per_month`, `last_login_days_ago`, `plan`, and `churned`.

Outputs are stored under `mini-project/outputs/`. The JSON report records the selected thresholds, all test metrics, business-value components, data split, device and Random Forest implementation used.

## Inference

After training, score a new CSV that contains the raw columns required by the feature engineer:

```bash
python mini-project/predict.py \
  --input-csv path/to/new_customers.csv \
  --checkpoint mini-project/outputs/churn_mlp_inference.pt
```

The inference checkpoint contains the MLP weights, exact feature order, training-set scaler parameters and validation-selected threshold. The input CSV should have one row per customer and the same raw feature semantics as the training data.

## How to interpret the comparison

- ROC-AUC and average precision describe ranking quality.
- Precision/recall/F1 describe the classification operating point after validation threshold selection.
- Net annual benefit and ROI translate predictions into the Month 1/2 business assumptions.
- The best model is selected by held-out **net annual benefit** for the report; do not use this test-selected winner to tune another experiment.
- If RF wins, that is a valid result. Small-to-medium tabular datasets often favour tree ensembles; this experiment measures the outcome instead of assuming deep learning wins.

## Reproducibility checklist

- [ ] The test set is not used for threshold selection.
- [ ] Static and sequence scalers use training customers only.
- [ ] The Month 2 feature list and ordering are preserved.
- [ ] The Random Forest source implementation is recorded in the report.
- [ ] The raw data path, seed, split sizes, device and epoch counts are recorded.
- [ ] The sequence generator is labelled as synthetic in all reports.
