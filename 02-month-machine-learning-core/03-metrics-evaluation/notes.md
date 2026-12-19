# Metrics & Evaluation — Engineering Notes

## Why Accuracy Lies

With 5% positive class, predicting "all negative" gives 95% accuracy — useless. Choose metrics aligned with **business cost**.

## Confusion Matrix (binary)

|              | Predicted +   | Predicted −   |
| :---         | :---          | :---          |
| **Actual +** | TP            | FN            |
| **Actual −** | FP            | TN            |

Derived:
- **Precision** = TP / (TP + FP) — "when we raise an alarm, how often are we right?"
- **Recall (Sensitivity)** = TP / (TP + FN) — "of all real positives, how many did we catch?"
- **Specificity** = TN / (TN + FP)
- **F1** = 2 · P · R / (P + R)

## Threshold-Free Metrics

### ROC Curve and AUC

- Plot TPR vs. FPR across all thresholds
- AUC = probability a random positive scores higher than a random negative
- **Rank-based formula** (Mann–Whitney U): equivalent to `(sum of positive ranks − n₊(n₊+1)/2) / (n₊·n₋)`
- Interpretation: 1.0 = perfect, 0.5 = random
- **Weakness**: over-optimistic on heavily imbalanced data (FPR denominator is huge)

### Precision-Recall Curve and AP / PR-AUC

- Plot Precision vs. Recall across thresholds
- **Average Precision (AP)** = Σ (Rₙ − Rₙ₋₁) · Pₙ — better than AUC-ROC on imbalanced sets
- PR-AUC = trapezoidal area (less common in practice than AP)
- **Use PR metrics for fraud, churn, disease detection, retrieval**

### Log-Loss (Cross-Entropy)

- `−(1/n) Σ [y log p + (1−y) log(1−p)]`
- Penalizes **confident wrong** predictions harshly
- Proper scoring rule — used directly as training objective for logistic regression

### Brier Score

- `mean((p − y)²)` — MSE on probabilities
- Decomposes into calibration + refinement; lower is better

### Calibration

Well-calibrated model: predicted 0.7 → true rate ≈ 0.7.
- Reliability diagram: bin predictions, plot mean predicted vs. observed
- **Platt scaling** (logistic on scores) or **isotonic regression** for post-hoc calibration
- Essential whenever probabilities feed into **expected value calculations**

## Cost-Sensitive Threshold Optimization

The optimal decision threshold is **not 0.5** when costs are asymmetric.

Given:
- `C_FN` = cost of missing a positive (e.g., lost annual revenue)
- `C_FP` = cost of a false alarm (e.g., campaign cost)
- `C_TP` = cost of a true positive intervention (e.g., discount)
- `C_TN` = 0 typically

Total cost = `TP·C_TP + FP·C_FP + FN·C_FN + TN·C_TN`

**Optimal threshold** = argmin over thresholds of total cost. Derivation:
- Threshold `t* = C_FP / (C_FP + C_FN)` for pure FP/FN cost
- With asymmetric intervention costs, do a **grid search** over `[0, 1]` on validation data

## Cross-Validation

- **K-Fold**: split into K parts, train on K−1, validate on 1, rotate
- **Stratified K-Fold**: preserve class ratio in every fold — **mandatory for classification**
- **Time-Series Split**: never leak future into past — use expanding window
- **Leakage rule**: fit scalers/encoders/feature-selectors inside each fold, not globally

## Evaluation Checklist

- [ ] Report at least one **threshold-free** metric (ROC-AUC + PR-AUC)
- [ ] Report metrics **per class** for imbalanced labels
- [ ] Inspect **confusion matrix** at chosen threshold
- [ ] Check **calibration** if probabilities are used downstream
- [ ] Compare against a **baseline** (majority, random, or heuristic)
- [ ] Report **uncertainty** (CV mean ± std or bootstrap CI)