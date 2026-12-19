"""Model factory — returns all three model types with month-2 settings."""
from __future__ import annotations

from . import _paths  # noqa: F401

from regression import LogisticRegressionGD  # from 01-regression
from trees import DecisionTreeClassifier, RandomForestClassifier  # from 02-...


def build_models() -> dict:
    """Return fresh, untrained models keyed by name.

    Each value is a callable returning an untrained estimator so that
    cross_val_score (and re-training) can produce fresh instances.
    """
    return {
        "logistic_regression": lambda: LogisticRegressionGD(
            lr=0.1, n_iter=2000, l2=0.01,
        ),
        "decision_tree": lambda: DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=20,
        ),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=40, max_depth=6, min_samples_leaf=20,
            max_features="sqrt", seed=42,
        ),
    }