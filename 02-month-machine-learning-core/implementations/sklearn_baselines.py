"""sklearn mirrors of every from-scratch model in Month 2.

Used by parity_harness.py to verify correctness, and by the mini-project
when we want a fast, battle-tested reference.
"""
from __future__ import annotations


def get_sklearn_baselines() -> dict:
    """Return a dict of fresh sklearn estimators keyed by our model names."""
    try:
        from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.ensemble import RandomForestClassifier
    except ImportError as e:  # pragma: no cover
        raise ImportError("pip install scikit-learn for parity checks") from e

    return {
        "ols": lambda: LinearRegression(),
        "ridge": lambda alpha=1.0: Ridge(alpha=alpha),
        "logistic": lambda C=1.0, max_iter=1000: LogisticRegression(
            C=C, max_iter=max_iter, solver="lbfgs"
        ),
        "decision_tree": lambda **kw: DecisionTreeClassifier(**kw),
        "random_forest": lambda **kw: RandomForestClassifier(**kw),
    }