"""Month 2-compatible metrics, validation threshold selection and business value."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, log_loss, precision_score, recall_score, roc_auc_score)


def intervention_value(y_true: np.ndarray, y_pred: np.ndarray, fees: np.ndarray,
                        intervention_cost: float = 5.0, uplift: float = 0.25) -> dict:
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=int).reshape(-1)
    fees = np.asarray(fees, dtype=float).reshape(-1)
    if not (len(y_true) == len(y_pred) == len(fees)):
        raise ValueError("y_true, y_pred and fees must have matching lengths")
    if not np.isin(y_true, [0, 1]).all() or not np.isin(y_pred, [0, 1]).all():
        raise ValueError("Targets and predictions must be binary")
    tp = (y_true == 1) & (y_pred == 1)
    n_intervened = int(y_pred.sum())
    saved_revenue = float(uplift * (fees[tp] * 12.0).sum())
    campaign_cost = float(n_intervened * intervention_cost)
    net = saved_revenue - campaign_cost
    return {
        "n_intervened": n_intervened,
        "true_positives": int(tp.sum()),
        "false_positives": int(((y_true == 0) & (y_pred == 1)).sum()),
        "campaign_cost": round(campaign_cost, 2),
        "expected_customers_saved": round(float(tp.sum() * uplift), 2),
        "expected_annual_revenue_saved": round(saved_revenue, 2),
        "net_annual_benefit": round(net, 2),
        "roi_pct": round((net / campaign_cost * 100.0) if campaign_cost > 0 else 0.0, 2),
    }


def optimize_business_threshold(y_val: np.ndarray, probabilities: np.ndarray, fees_val: np.ndarray,
                                intervention_cost: float = 5.0, uplift: float = 0.25) -> dict:
    probabilities = np.asarray(probabilities, dtype=float).reshape(-1)
    # Candidate thresholds include a regular grid and observed validation scores.
    candidates = np.unique(np.concatenate([np.linspace(0.05, 0.95, 91), probabilities]))
    best = None
    for threshold in candidates:
        predictions = (probabilities >= threshold).astype(int)
        value = intervention_value(y_val, predictions, fees_val, intervention_cost, uplift)
        if best is None or value["net_annual_benefit"] > best["business_value"]["net_annual_benefit"]:
            best = {"threshold": float(threshold), "business_value": value}
    if best is None:
        raise RuntimeError("No candidate thresholds were evaluated")
    return best


def evaluate_probabilities(name: str, y_true: np.ndarray, probabilities: np.ndarray,
                           fees: np.ndarray, threshold: float,
                           intervention_cost: float = 5.0, uplift: float = 0.25) -> dict:
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    probabilities = np.clip(np.asarray(probabilities, dtype=float).reshape(-1), 1e-7, 1.0 - 1e-7)
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "model": name,
        "threshold": round(float(threshold), 5),
        "roc_auc": round(float(roc_auc_score(y_true, probabilities)), 4) if len(np.unique(y_true)) == 2 else None,
        "average_precision": round(float(average_precision_score(y_true, probabilities)), 4),
        "log_loss": round(float(log_loss(y_true, probabilities, labels=[0, 1])), 4),
        "accuracy": round(float(accuracy_score(y_true, predictions)), 4),
        "precision": round(float(precision_score(y_true, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, predictions, zero_division=0)), 4),
        "confusion": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)},
        "business_value": intervention_value(y_true, predictions, fees, intervention_cost, uplift),
    }


def evaluate_hard_predictions(name: str, y_true: np.ndarray, y_pred: np.ndarray,
                              fees: np.ndarray, intervention_cost: float = 5.0,
                              uplift: float = 0.25) -> dict:
    """Evaluate a deterministic rule without pretending it emits calibrated probabilities."""
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=int).reshape(-1)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "model": name, "threshold": "heuristic",
        "roc_auc": round(float(roc_auc_score(y_true, y_pred)), 4) if len(np.unique(y_true)) == 2 else None,
        "average_precision": round(float(average_precision_score(y_true, y_pred)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)},
        "business_value": intervention_value(y_true, y_pred, fees, intervention_cost, uplift),
    }
