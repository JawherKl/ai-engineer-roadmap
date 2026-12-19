"""Minimal sklearn-style Pipeline: chain transformers + estimator."""
from __future__ import annotations


class Pipeline:
    """Sequential transformer pipeline terminated by an estimator.

    steps: list of (name, transformer_or_estimator).
           The last step must implement `.fit` and either `.predict` or `.predict_proba`.
    """

    def __init__(self, steps: list[tuple[str, object]]):
        self.steps = list(steps)

    # --- introspection helpers --------------------------------------------
    @property
    def named_steps(self) -> dict[str, object]:
        return dict(self.steps)

    @property
    def final_estimator(self):
        return self.steps[-1][1]

    # --- core API ---------------------------------------------------------
    def _transform_through(self, X, upto: int | None = None):
        for _, step in self.steps[:upto]:
            if hasattr(step, "transform"):
                X = step.transform(X)
        return X

    def _fit_transform_through(self, X, y):
        for name, step in self.steps[:-1]:
            if hasattr(step, "fit_transform"):
                X = step.fit_transform(X)
            elif hasattr(step, "fit") and hasattr(step, "transform"):
                X = step.fit(X).transform(X)
            else:
                raise TypeError(f"step '{name}' must implement fit+transform")
        return X

    def fit(self, X, y) -> "Pipeline":
        Xt = self._fit_transform_through(X, y)
        self.final_estimator.fit(Xt, y)
        return self

    def predict(self, X):
        Xt = self._transform_through(X, upto=len(self.steps) - 1)
        return self.final_estimator.predict(Xt)

    def predict_proba(self, X):
        Xt = self._transform_through(X, upto=len(self.steps) - 1)
        if not hasattr(self.final_estimator, "predict_proba"):
            raise AttributeError(
                f"{type(self.final_estimator).__name__} has no predict_proba"
            )
        return self.final_estimator.predict_proba(Xt)