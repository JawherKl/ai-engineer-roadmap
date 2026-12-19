# Decision Trees & Random Forests — Engineering Notes

## Decision Tree Intuition

A tree greedily partitions the feature space to minimize impurity.

### Splitting criteria

| Criterion | Formula (binary) | Notes |
| :--- | :--- | :--- |
| **Gini** | `1 − p² − (1−p)²` | fast, default in sklearn |
| **Entropy** | `−p log₂p − (1−p) log₂(1−p)` | slightly slower, symmetric |
| **MSE** | `Var(y_left) + Var(y_right)` weighted | for regression |

### Training algorithm (greedy)

1. For each feature, sort values and scan candidate thresholds (midpoints).
2. Pick the `(feature, threshold)` minimizing weighted child impurity.
3. Recurse on left (`x ≤ t`) and right (`x > t`).
4. Stop when `depth ≥ max_depth`, or `n < min_samples_split`, or node is pure, or no split improves impurity.

### Complexity

- Naive per node: `O(n · d · log n)` (sort + scan)
- Full tree: roughly `O(n · d · log n · depth)` — fine for tabular sizes up to ~100k rows

### Interpretability

A tree is a **piecewise-constant** function. Each root-to-leaf path is a decision rule. Feature importance = weighted impurity decrease.

### Bias–Variance

- Shallow tree → **high bias, low variance** (underfitting)
- Deep tree → **low bias, high variance** (overfitting)
- Prune via `max_depth`, `min_samples_leaf`, or cost-complexity pruning

## Random Forest

**Ensemble of decorrelated trees.** Variance reduction via averaging.

### Algorithm

For each tree `t = 1…T`:
1. Draw `n` rows **with replacement** (bootstrap sample)
2. At each split, consider only a random subset of `m` features (`m = √d` default for classification)
3. Grow tree to `max_depth` (usually deep)
4. Aggregate: predict_proba = mean of leaf probabilities

### Why it works

- **Bagging** reduces variance: `Var(avg) = ρ·σ² + (1−ρ)·σ²/T`. Even with correlation `ρ`, more trees shrink variance.
- **Feature subsampling** decorrelates trees → lower `ρ` → bigger variance reduction.
- **OOB (out-of-bag) estimate**: each tree sees ~63.2% of data; the rest is a free validation set per tree.

### Hyperparameters that matter most

| Param | Effect |
| :--- | :--- |
| `n_estimators` | More is better, diminishing returns after ~100 |
| `max_depth` | Controls complexity; None = full growth (often fine) |
| `min_samples_leaf` | Regularization; 1–10 typical |
| `max_features` | `"sqrt"` for classification, `"log2"` for high-dim, `1.0` = bagging |

### Feature Importance

**Gini importance** = total weighted impurity decrease from splits on feature `j`.
Biased toward high-cardinality features; prefer **permutation importance** for causality.

## Common Pitfalls

- **Data leakage**: tree memorizes IDs if you leave them as features
- **No scaling needed**: trees are scale-invariant (unlike linear models)
- **Extrapolation**: trees **cannot** predict outside training range — critical for regression
- **Imbalanced classes**: use `class_weight="balanced"` or threshold tuning instead of accuracy
- **Continuous features**: sorting dominates training time; binning hurts accuracy