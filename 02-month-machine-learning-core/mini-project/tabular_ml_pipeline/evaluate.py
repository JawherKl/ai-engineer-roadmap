"""Metrics + business value + threshold optimization."""
from __future__ import annotations

import numpy as np

from . import _paths  # noqa: F401
from metrics import (  # from 03-metrics-evaluation
    classification_metrics,
    roc_auc,
    average_precision,
    log_loss,
    optimize_threshold,
)


def intervention_value(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    fees: np.ndarray,
    intervention_cost: float = 5.0,
    uplift: float = 0.25,
) -> dict:
    """Expected annual profit from running the retention campaign on predicted positives.

    TP: intervene, save with probability `uplift` → expected gain = uplift·12·fee − cost
    FP: intervene, save 0 → gain = −cost
    FN, TN: no action → gain = 0
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    fees = np.asarray(fees, dtype=float)

    tp_mask = (y_true == 1) & (y_pred == 1)
    n_intervened = int(y_pred.sum())

    saved_revenue = float(uplift * (fees[tp_mask] * 12.0).sum())
    campaign_cost = float(n_intervened * intervention_cost)
    net = saved_revenue - campaign_cost
    roi = net / campaign_cost if campaign_cost > 0 else 0.0

    return {
        "n_intervened": n_intervened,
        "true_positives": int(tp_mask.sum()),
        "false_positives": int(((y_true == 0) & (y_pred == 1)).sum()),
        "campaign_cost": round(campaign_cost, 2),
        "expected_customers_saved": round(float(tp_mask.sum() * uplift), 2),
        "expected_annual_revenue_saved": round(saved_revenue, 2),
        "net_annual_benefit": round(net, 2),
        "roi_pct": round(roi * 100, 2),
    }


def make_cost_fn(fees: np.ndarray, intervention_cost: float = 5.0,
                 uplift: float = 0.25):
    """Threshold-optimizer cost function: minimize −net_benefit."""
    def _cost(y_true, y_pred):
        return -intervention_value(y_true, y_pred, fees, intervention_cost, uplift)["net_annual_benefit"]
    return _cost


def threshold_sweep(y_val, val_scores, val_fees,
                    intervention_cost: float = 5.0, uplift: float = 0.25) -> dict:
    """Find the threshold on validation set that maximizes net annual benefit."""
    return optimize_threshold(y_val, val_scores,
                              make_cost_fn(val_fees, intervention_cost, uplift))


def evaluate_model(name: str, y_true: np.ndarray, y_prob: np.ndarray,
                   fees: np.ndarray, threshold: float,
                   intervention_cost: float = 5.0, uplift: float = 0.25) -> dict:
    """Full report for one model at a given threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = classification_metrics(y_true, y_pred)
    bv = intervention_value(y_true, y_pred, fees, intervention_cost, uplift)
    return {
        "model": name,
        "threshold": round(float(threshold), 4),
        "roc_auc": round(roc_auc(y_true, y_prob), 4),
        "average_precision": round(average_precision(y_true, y_prob), 4),
        "log_loss": round(log_loss(y_true, y_prob), 4),
        "accuracy": round(cm["accuracy"], 4),
        "precision": round(cm["precision"], 4),
        "recall": round(cm["recall"], 4),
        "f1": round(cm["f1"], 4),
        "confusion": {"tp": cm["tp"], "fp": cm["fp"],
                      "fn": cm["fn"], "tn": cm["tn"]},
        "business_value": bv,
    }