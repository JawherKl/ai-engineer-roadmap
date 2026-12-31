"""Dependency-light numerical drift utilities (PSI + summary report)."""
from __future__ import annotations
import numpy as np


def population_stability_index(reference, current, bins: int = 10, epsilon: float = 1e-6) -> float:
    """Calculate PSI for two numeric samples using reference quantile bins."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if ref.size == 0 or cur.size == 0:
        raise ValueError("reference and current must both contain finite observations")
    if bins < 2:
        raise ValueError("bins must be at least 2")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if edges.size < 2:
        # Constant reference: give it a small interval so np.histogram is well-defined.
        edges = np.array([ref[0] - 0.5, ref[0] + 0.5])
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf
    ref_pct = np.histogram(ref, bins=edges)[0].astype(float) / ref.size
    cur_pct = np.histogram(cur, bins=edges)[0].astype(float) / cur.size
    ref_pct = np.clip(ref_pct, epsilon, None)
    cur_pct = np.clip(cur_pct, epsilon, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def psi_status(psi: float) -> str:
    if psi < 0.10:
        return "stable"
    if psi < 0.25:
        return "moderate_shift"
    return "significant_shift"


def drift_report(reference: dict[str, object], current: dict[str, object], bins: int = 10) -> dict:
    missing = set(reference) - set(current)
    if missing:
        raise ValueError(f"current data missing reference features: {sorted(missing)}")
    features = {}
    for name, ref_values in reference.items():
        score = population_stability_index(ref_values, current[name], bins=bins)
        features[name] = {"psi": round(score, 6), "status": psi_status(score)}
    return {"feature_count": len(features), "features": features,
            "shifted_features": [k for k, v in features.items() if v["status"] != "stable"]}

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    baseline = {"monthly_fee": rng.normal(50, 8, 1000), "sessions": rng.normal(12, 3, 1000)}
    live = {"monthly_fee": rng.normal(52, 8, 1000), "sessions": rng.normal(8, 4, 1000)}
    print(drift_report(baseline, live))
