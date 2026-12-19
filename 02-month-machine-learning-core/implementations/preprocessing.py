"""Sklearn-compatible preprocessing primitives built from scratch."""
from __future__ import annotations

import numpy as np


class StandardScaler:
    """Column-wise z-score with fit/transform separation (no test-set leakage)."""

    def __init__(self, with_mean: bool = True, with_std: bool = True):
        self.with_mean = with_mean
        self.with_std = with_std

    def fit(self, X: np.ndarray) -> "StandardScaler":
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0) if self.with_mean else np.zeros(X.shape[1])
        self.std_ = X.std(axis=0) if self.with_std else np.ones(X.shape[1])
        self.std_ = np.where(self.std_ == 0, 1.0, self.std_)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=float) * self.std_ + self.mean_


class OneHotEncoder:
    """One-hot encoder for 1-D categorical arrays; unknown categories → all zeros."""

    def __init__(self, drop_first: bool = False):
        self.drop_first = drop_first

    def fit(self, X) -> "OneHotEncoder":
        X = np.asarray(X)
        self.categories_ = [sorted(set(X.tolist()))]
        if self.drop_first and len(self.categories_[0]) > 1:
            self.active_categories_ = self.categories_[0][1:]
        else:
            self.active_categories_ = self.categories_[0]
        self.n_features_out_ = len(self.active_categories_)
        return self

    def transform(self, X) -> np.ndarray:
        X = np.asarray(X)
        out = np.zeros((len(X), self.n_features_out_), dtype=float)
        for j, cat in enumerate(self.active_categories_):
            out[X == cat, j] = 1.0
        return out

    def fit_transform(self, X) -> np.ndarray:
        return self.fit(X).transform(X)