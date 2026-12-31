"""Stratified split and train-only standardization helpers."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split


def stratified_indices(y: np.ndarray, seed: int = 42) -> dict[str, np.ndarray]:
    y = np.asarray(y, dtype=int)
    if len(np.unique(y)) != 2:
        raise ValueError("Need both churn classes to create a stratified split")
    indices = np.arange(len(y))
    train_val, test = train_test_split(indices, test_size=0.2, random_state=seed, stratify=y)
    train, val = train_test_split(train_val, test_size=0.25, random_state=seed, stratify=y[train_val])
    return {"train": train, "validation": val, "test": test}


def fit_standardizer(X_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.asarray(X_train, dtype=np.float32).mean(axis=0)
    scale = np.asarray(X_train, dtype=np.float32).std(axis=0)
    scale[scale == 0] = 1.0
    return mean, scale


def transform_standardizer(X: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return ((np.asarray(X, dtype=np.float32) - mean) / scale).astype(np.float32)
