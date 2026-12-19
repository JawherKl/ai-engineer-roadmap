"""Parity & performance benchmark: from-scratch vs sklearn.

Runs both implementations on the same dataset and reports:
  - metric difference (must be < tolerance to PASS)
  - training time ratio (sklearn / ours)

Run: python implementations/parity_harness.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

# --- Path setup ---
_M2_ROOT = Path(__file__).resolve().parents[1]
for subdir in ["01-regression", "02-decision-trees-random-forest",
               "03-metrics-evaluation"]:
    p = str(_M2_ROOT / subdir)
    if p not in sys.path:
        sys.path.insert(0, p)

from regression import (  # noqa: E402
    LinearRegressionClosedForm,
    LogisticRegressionGD,
    StandardScaler as RegScaler,
)
from trees import DecisionTreeClassifier, RandomForestClassifier  # noqa: E402
from metrics import roc_auc  # noqa: E402


# ---------------------------------------------------------------------------
# Individual parity checks
# ---------------------------------------------------------------------------
def check_ols(X_tr, y_tr, X_te, y_te) -> dict:
    from sklearn.linear_model import LinearRegression
    t0 = time.perf_counter()
    ours = LinearRegressionClosedForm(l2=0.0).fit(X_tr, y_tr)
    t_ours = time.perf_counter() - t0

    t0 = time.perf_counter()
    sk = LinearRegression().fit(X_tr, y_tr)
    t_sk = time.perf_counter() - t0

    coef_diff = float(np.max(np.abs(ours.w_ - np.r_[sk.intercept_, sk.coef_])))
    pred_diff = float(np.max(np.abs(ours.predict(X_te) - sk.predict(X_te))))
    return {
        "check": "OLS (closed-form)",
        "metric": "max coef diff",
        "value": coef_diff,
        "tolerance": 1e-8,
        "pass": coef_diff < 1e-8,
        "t_ours_s": round(t_ours, 4),
        "t_sklearn_s": round(t_sk, 4),
        "extra": f"pred_diff={pred_diff:.2e}",
    }


def check_logistic(X_tr, y_tr, X_te, y_te) -> dict:
    from sklearn.linear_model import LogisticRegression
    scaler = RegScaler().fit(X_tr)
    Xtr_s, Xte_s = scaler.transform(X_tr), scaler.transform(X_te)

    t0 = time.perf_counter()
    ours = LogisticRegressionGD(lr=0.3, n_iter=3000, l2=0.01).fit(Xtr_s, y_tr)
    t_ours = time.perf_counter() - t0

    t0 = time.perf_counter()
    sk = LogisticRegression(C=1.0 / 0.01, max_iter=2000).fit(Xtr_s, y_tr)
    t_sk = time.perf_counter() - t0

    auc_ours = roc_auc(y_te, ours.predict_proba(Xte_s))
    auc_sk = roc_auc(y_te, sk.predict_proba(Xte_s)[:, 1])
    auc_diff = float(abs(auc_ours - auc_sk))
    return {
        "check": "Logistic Regression",
        "metric": "test ROC-AUC diff",
        "value": auc_diff,
        "tolerance": 0.02,
        "pass": auc_diff < 0.02,
        "t_ours_s": round(t_ours, 4),
        "t_sklearn_s": round(t_sk, 4),
        "extra": f"AUC ours={auc_ours:.3f} sk={auc_sk:.3f}",
    }


def check_decision_tree(X_tr, y_tr, X_te, y_te) -> dict:
    from sklearn.tree import DecisionTreeClassifier as SkTree
    t0 = time.perf_counter()
    ours = DecisionTreeClassifier(max_depth=6, min_samples_leaf=10).fit(X_tr, y_tr)
    t_ours = time.perf_counter() - t0

    t0 = time.perf_counter()
    sk = SkTree(max_depth=6, min_samples_leaf=10, random_state=0).fit(X_tr, y_tr)
    t_sk = time.perf_counter() - t0

    auc_ours = roc_auc(y_te, ours.predict_proba(X_te))
    auc_sk = roc_auc(y_te, sk.predict_proba(X_te)[:, 1])
    auc_diff = float(abs(auc_ours - auc_sk))
    return {
        "check": "Decision Tree",
        "metric": "test ROC-AUC diff",
        "value": auc_diff,
        "tolerance": 0.02,
        "pass": auc_diff < 0.02,
        "t_ours_s": round(t_ours, 4),
        "t_sklearn_s": round(t_sk, 4),
        "extra": f"AUC ours={auc_ours:.3f} sk={auc_sk:.3f}",
    }


def check_random_forest(X_tr, y_tr, X_te, y_te) -> dict:
    from sklearn.ensemble import RandomForestClassifier as SkForest
    t0 = time.perf_counter()
    ours = RandomForestClassifier(
        n_estimators=30, max_depth=6, min_samples_leaf=10,
        max_features="sqrt", seed=42,
    ).fit(X_tr, y_tr)
    t_ours = time.perf_counter() - t0

    t0 = time.perf_counter()
    sk = SkForest(
        n_estimators=30, max_depth=6, min_samples_leaf=10,
        max_features="sqrt", random_state=42,
    ).fit(X_tr, y_tr)
    t_sk = time.perf_counter() - t0

    auc_ours = roc_auc(y_te, ours.predict_proba(X_te))
    auc_sk = roc_auc(y_te, sk.predict_proba(X_te)[:, 1])
    auc_diff = float(abs(auc_ours - auc_sk))
    return {
        "check": "Random Forest",
        "metric": "test ROC-AUC diff",
        "value": auc_diff,
        "tolerance": 0.03,
        "pass": auc_diff < 0.03,
        "t_ours_s": round(t_ours, 4),
        "t_sklearn_s": round(t_sk, 4),
        "extra": f"AUC ours={auc_ours:.3f} sk={auc_sk:.3f}",
    }


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------
def _make_synthetic(n: int = 2000, d: int = 8, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    beta = rng.normal(size=d)
    logit = X @ beta * 0.5 + rng.normal(size=n) * 0.8
    y = (logit > np.median(logit)).astype(int)
    split = int(n * 0.8)
    return X[:split], X[split:], y[:split], y[split:]


def run_all_parity_checks(verbose: bool = True) -> list[dict]:
    """Run every parity check and return the list of results."""
    X_tr, X_te, y_tr, y_te = _make_synthetic()

    checks = [
        check_ols(X_tr, y_tr, X_te, y_te),
        check_logistic(X_tr, y_tr, X_te, y_te),
        check_decision_tree(X_tr, y_tr, X_te, y_te),
        check_random_forest(X_tr, y_tr, X_te, y_te),
    ]

    if verbose:
        print("═" * 92)
        print(f"{'Check':<22} {'Metric':<20} {'Value':>10} {'Tol':>8} "
              f"{'Result':>8} {'ours(s)':>9} {'sk(s)':>9}")
        print("─" * 92)
        for r in checks:
            status = "✅ PASS" if r["pass"] else "❌ FAIL"
            print(f"{r['check']:<22} {r['metric']:<20} "
                  f"{r['value']:>10.4g} {r['tolerance']:>8.2g} "
                  f"{status:>8} {r['t_ours_s']:>9.3f} {r['t_sklearn_s']:>9.3f}")
        print("─" * 92)
        n_pass = sum(r["pass"] for r in checks)
        print(f"Result: {n_pass}/{len(checks)} parity checks passed")
        print("═" * 92)

    return checks


if __name__ == "__main__":
    results = run_all_parity_checks(verbose=True)
    n_fail = sum(not r["pass"] for r in results)
    sys.exit(0 if n_fail == 0 else 1)