"""Cross-validation utilities built from scratch, verified vs sklearn."""
from __future__ import annotations

from typing import Callable

import numpy as np

# Metrics imported lazily from sibling module to avoid top-level import issues
def _import_metric(scoring: str):
    import sys
    from pathlib import Path
    m_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(m_root / "03-metrics-evaluation"))
    from metrics import roc_auc, average_precision, classification_metrics
    sys.path.pop(0)
    if scoring == "roc_auc":
        return roc_auc
    if scoring == "average_precision":
        return average_precision
    if scoring == "accuracy":
        return lambda y, p: classification_metrics(y, p)["accuracy"]
    if scoring == "f1":
        return lambda y, p: classification_metrics(y, p)["f1"]
    raise ValueError(f"unknown scoring: {scoring}")


def train_test_split(
    X,
    y,
    test_size: float | int = 0.2,
    stratify: np.ndarray | None = None,
    random_state: int = 42,
):
    """Sklearn-compatible train/test split with optional stratification."""
    X = np.asarray(X)
    y = np.asarray(y)
    n = len(X)
    n_test = int(n * test_size) if isinstance(test_size, float) else int(test_size)
    rng = np.random.default_rng(random_state)

    if stratify is not None:
        s = np.asarray(stratify)
        idx_tr, idx_te = [], []
        for cls in np.unique(s):
            cls_idx = np.where(s == cls)[0]
            rng.shuffle(cls_idx)
            k = max(1, int(len(cls_idx) * test_size))
            idx_te.append(cls_idx[:k])
            idx_tr.append(cls_idx[k:])
        idx_tr = np.concatenate(idx_tr)
        idx_te = np.concatenate(idx_te)
        rng.shuffle(idx_tr)
        rng.shuffle(idx_te)
    else:
        idx = np.arange(n)
        rng.shuffle(idx)
        idx_te, idx_tr = idx[:n_test], idx[n_test:]

    return X[idx_tr], X[idx_te], y[idx_tr], y[idx_te]


class StratifiedKFold:
    """K-fold splitter that preserves class proportions in each fold."""

    def __init__(self, n_splits: int = 5, shuffle: bool = True, random_state: int = 42):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def split(self, X, y):
        y = np.asarray(y)
        n = len(y)
        rng = np.random.default_rng(self.random_state)

        fold_assignments = np.zeros(n, dtype=int)
        for cls in np.unique(y):
            cls_idx = np.where(y == cls)[0]
            if self.shuffle:
                rng.shuffle(cls_idx)
            for i, idx in enumerate(cls_idx):
                fold_assignments[idx] = i % self.n_splits

        for k in range(self.n_splits):
            val_mask = fold_assignments == k
            tr_idx = np.where(~val_mask)[0]
            va_idx = np.where(val_mask)[0]
            yield tr_idx, va_idx


def cross_val_score(
    model_factory: Callable[[], object],
    X: np.ndarray,
    y: np.ndarray,
    cv: StratifiedKFold,
    scoring: str = "roc_auc",
) -> dict:
    """Return per-fold scores + mean/std for a scikit-learn-style estimator."""
    metric_fn = _import_metric(scoring)
    scores = []
    for tr_idx, va_idx in cv.split(X, y):
        model = model_factory()
        model.fit(X[tr_idx], y[tr_idx])
        y_prob = model.predict_proba(X[va_idx])
        scores.append(float(metric_fn(y[va_idx], y_prob)))
    return {
        "scores": scores,
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "n_splits": len(scores),
        "scoring": scoring,
    }