# Mini-Project — Churn Predictive Model (Month 2 Capstone)

## Story Continues from Month 1

Month 1 found a **statistical** at-risk segment with the rule:
> `support_tickets ≥ 3 AND last_login_days_ago ≥ 20`

and quantified an **ROI of ~1,088%** from running a retention campaign on it.

**Month 2 asks:** Can a **trained model** beat this heuristic on **net annual benefit** — the same metric the CFO cares about?

## Method

1. **Feature engineering** — one-hot plan, derived engagement score, ticket intensity, inactivity flag
2. **Train/val/test split** (60/20/20) — stratify on target
3. **Fit three models** on train:
   - `LogisticRegressionGD` (from `01-regression/`)
   - `DecisionTreeClassifier` (from `02-decision-trees-random-forest/`)
   - `RandomForestClassifier` (from `02-decision-trees-random-forest/`)
4. **Optimize decision threshold** on validation using the **business cost function**
5. **Evaluate on test** — report:
   - ROC-AUC, PR-AUC, precision, recall, F1
   - Confusion matrix
   - Expected annual revenue saved, campaign cost, net benefit, ROI
6. **Compare** against two baselines:
   - **Baseline A**: predict "all churn" (recall=1, maximally aggressive)
   - **Baseline B**: Month 1 rule (support ≥ 3 AND last_login ≥ 20)
7. **Pick the winner** and write `outputs/month2_value_report.json`

## Business Cost Function

For each customer with monthly fee `f`:
- **True positive**: intervene (`-$5`), save with probability `u=0.25` → gain `u·12·f − 5`
- **False positive**: intervene (`-$5`) → gain `-5`
- **False negative**: no action → gain `0` (same as baseline)
- **True negative**: no action → gain `0`

Total incremental profit = `Σ gains`. Threshold picked to **maximize this** on validation set.

## Run

```bash
cd mini-project
python run_pipeline.py
```

Outputs:
- `outputs/month2_value_report.json`
- `outputs/model_comparison.csv`
- `outputs/test_predictions.csv`

## Success Criteria

- [ ] At least one model beats the Month 1 rule on **net annual benefit**
- [ ] All three models beat "all-positive" baseline
- [ ] Final report includes ROC-AUC, PR-AUC, confusion matrix, and ROI for every model
- [ ] Reproducible from a clean repo (regenerates Month 1 data if not present)