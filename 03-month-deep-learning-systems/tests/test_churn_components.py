import numpy as np
import pandas as pd

from pytorch_churn_pipeline.evaluate import intervention_value, optimize_business_threshold
from pytorch_churn_pipeline.features import FEATURE_NAMES, engineer_features, synthesize_usage_sequences
from pytorch_churn_pipeline.splits import fit_standardizer, stratified_indices


def sample_frame(n=200, seed=5):
    rng = np.random.default_rng(seed)
    sessions = rng.integers(1, 24, n)
    recency = rng.integers(0, 50, n)
    tickets = rng.poisson(2.0, n)
    risk = 0.07 * recency - 0.06 * sessions + 0.25 * tickets + rng.normal(0, 0.8, n)
    return pd.DataFrame({
        "monthly_fee": rng.uniform(20, 100, n), "tenure_months": rng.integers(1, 60, n),
        "support_tickets": tickets, "sessions_per_month": sessions,
        "last_login_days_ago": recency, "plan": rng.choice(["basic", "standard", "pro"], n),
        "churned": (risk > np.median(risk)).astype(int),
    })


def test_month2_feature_schema_and_sequence_shape():
    df = sample_frame()
    X, y, names = engineer_features(df)
    seq = synthesize_usage_sequences(df, time_steps=12)
    assert X.shape == (len(df), 11)
    assert names == FEATURE_NAMES
    assert set(np.unique(y)) == {0, 1}
    assert seq.shape == (len(df), 12, 3)
    assert np.isfinite(seq).all()


def test_split_is_disjoint_and_scaler_uses_passed_training_data_only():
    df = sample_frame()
    _, y, _ = engineer_features(df)
    indices = stratified_indices(y, seed=9)
    all_indices = np.concatenate(list(indices.values()))
    assert len(np.unique(all_indices)) == len(df)
    assert set(all_indices) == set(range(len(df)))
    X = np.arange(60, dtype=np.float32).reshape(20, 3)
    mean, scale = fit_standardizer(X[:10])
    assert np.allclose(mean, X[:10].mean(axis=0))
    assert np.allclose(scale, X[:10].std(axis=0))


def test_business_value_and_validation_threshold():
    y = np.array([1, 1, 0, 0])
    pred = np.array([1, 0, 1, 0])
    fees = np.array([50, 60, 70, 80], dtype=float)
    value = intervention_value(y, pred, fees, intervention_cost=5, uplift=0.25)
    assert value["n_intervened"] == 2
    assert value["true_positives"] == 1
    assert value["false_positives"] == 1
    optimized = optimize_business_threshold(y, np.array([0.9, 0.6, 0.55, 0.1]), fees)
    assert 0.0 <= optimized["threshold"] <= 1.0
    assert "net_annual_benefit" in optimized["business_value"]
