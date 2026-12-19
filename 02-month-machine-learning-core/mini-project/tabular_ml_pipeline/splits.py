"""Stratified three-way split + scaler (fit on train only)."""
from __future__ import annotations

import numpy as np

from . import _paths  # noqa: F401
from preprocessing import StandardScaler as _Scaler  # from implementations/


def stratified_three_way_split(
    X: np.ndarray,
    y: np.ndarray,
    fees: np.ndarray,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
    seed: int = 42,
):
    """Stratified train/val/test split. Returns 9 arrays + 3 index arrays."""
    rng = np.random.default_rng(seed)

    def _split_three(idxs):
        n = len(idxs)
        n_tr = int(n * train_frac)
        n_va = int(n * val_frac)
        return idxs[:n_tr], idxs[n_tr:n_tr + n_va], idxs[n_tr + n_va:]

    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    rng.shuffle(pos)
    rng.shuffle(neg)

    p_tr, p_va, p_te = _split_three(pos)
    n_tr, n_va, n_te = _split_three(neg)

    tr_idx = np.concatenate([p_tr, n_tr])
    va_idx = np.concatenate([p_va, n_va])
    te_idx = np.concatenate([p_te, n_te])
    rng.shuffle(tr_idx)
    rng.shuffle(va_idx)
    rng.shuffle(te_idx)

    return {
        "X_tr": X[tr_idx], "X_va": X[va_idx], "X_te": X[te_idx],
        "y_tr": y[tr_idx], "y_va": y[va_idx], "y_te": y[te_idx],
        "f_tr": fees[tr_idx], "f_va": fees[va_idx], "f_te": fees[te_idx],
        "idx_tr": tr_idx, "idx_va": va_idx, "idx_te": te_idx,
    }


def fit_scaler(X_train: np.ndarray):
    """Fit StandardScaler on train only. Returns (transform_train, transform_eval) closures."""
    sc = _Scaler().fit(X_train)
    return sc