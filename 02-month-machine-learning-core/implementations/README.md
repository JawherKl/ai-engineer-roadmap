# `implementations/` — Reusable ML Library

Two jobs:

1. **Verify** our from-scratch implementations against sklearn (parity harness).
2. **Supply** reliable utility code (Pipeline, Cross-Val, Preprocessing) that
   downstream modules (`tabular_ml_pipeline/`, Month 3+) consume.

## The Golden Rule

> Never trust a from-scratch implementation until it matches an established
> reference on the same data within a documented tolerance.

Every algorithm we wrote in `01-regression/` → `04-optimization/` has a
sklearn mirror here, and `parity_harness.py` runs both side-by-side and prints
a pass/fail table.

## Modules

| File | Purpose |
| :--- | :--- |
| `preprocessing.py` | `StandardScaler`, `OneHotEncoder` — sklearn-compatible API |
| `model_selection.py` | `train_test_split`, `StratifiedKFold`, `cross_val_score` |
| `pipeline.py` | Minimal `Pipeline` class (chaining transformers + estimator) |
| `sklearn_baselines.py` | sklearn wrappers for every from-scratch model |
| `parity_harness.py` | Runs all parity checks + timing benchmarks |

## Usage

```python
from implementations import (
    StandardScaler, OneHotEncoder, Pipeline,
    StratifiedKFold, cross_val_score, train_test_split,
    get_sklearn_baselines,
)
```
## Run Parity Harness

```bash
cd 02-month-machine-learning-core
python implementations/parity_harness.py
```

Expected output: a table where every model's sklearn-vs-ours parity passes.
This is the proof-of-correctness artifact to commit alongside the code.