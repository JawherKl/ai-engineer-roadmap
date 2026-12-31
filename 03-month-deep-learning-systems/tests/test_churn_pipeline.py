import numpy as np
import pandas as pd

from pytorch_churn_pipeline.pipeline import run_churn_pipeline


def make_data(n=360, seed=21):
    rng = np.random.default_rng(seed)
    sessions = rng.integers(1, 25, n)
    recency = rng.integers(0, 60, n)
    tickets = rng.poisson(2.0, n)
    score = 0.07 * recency - 0.06 * sessions + 0.25 * tickets + rng.normal(0, 0.8, n)
    return pd.DataFrame({
        "monthly_fee": rng.uniform(20, 120, n),
        "tenure_months": rng.integers(1, 72, n),
        "support_tickets": tickets,
        "sessions_per_month": sessions,
        "last_login_days_ago": recency,
        "plan": rng.choice(["basic", "standard", "pro"], n),
        "churned": (score > np.median(score)).astype(int),
    })


def test_end_to_end_pipeline_writes_report_and_inference_checkpoint(tmp_path):
    report = run_churn_pipeline(
        df=make_data(), out_dir=tmp_path / "artifacts", repo_root=tmp_path / "empty_repo",
        epochs=2, batch_size=32, seed=7, device="cpu",
    )
    assert report["dataset"]["n_total"] == 360
    assert set(report["results"]) >= {
        "month1_rule_baseline", "month2_random_forest", "month3_mlp", "month3_lstm"
    }
    output = tmp_path / "artifacts"
    assert (output / "month3_value_report.json").exists()
    assert (output / "model_comparison.csv").exists()
    assert (output / "training_curves.png").exists()
    assert (output / "churn_mlp_inference.pt").exists()
