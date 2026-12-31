"""End-to-end PyTorch churn pipeline: Month 1 rule -> Month 2 RF -> Month 3 MLP/LSTM."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier as SklearnRandomForestClassifier
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from implementations.common import resolve_device, seed_everything
from implementations.trainer import Trainer
from .data import load_churn_data
from .evaluate import (evaluate_hard_predictions, evaluate_probabilities,
                      intervention_value, optimize_business_threshold)
from .features import FEATURE_NAMES, engineer_features, synthesize_usage_sequences
from .models import build_lstm, build_mlp
from .splits import fit_standardizer, stratified_indices, transform_standardizer


def _repo_root() -> Path:
    # .../repo/03-month/mini-project/pytorch_churn_pipeline/pipeline.py
    return Path(__file__).resolve().parents[3]


def _build_reference_forest(repo_root: Path):
    """Prefer the Month 2 from-scratch RF; fall back to an equivalent sklearn mirror."""
    month2_tree_file = repo_root / "02-month-machine-learning-core" / "02-decision-trees-random-forest" / "trees.py"
    if month2_tree_file.exists():
        try:
            spec = importlib.util.spec_from_file_location("_month2_tree_reference", month2_tree_file)
            if spec is None or spec.loader is None:
                raise ImportError("Could not create an import spec for Month 2 trees.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            model = module.RandomForestClassifier(
                n_estimators=40, max_depth=6, min_samples_leaf=20,
                max_features="sqrt", seed=42,
            )
            return model, "month2_from_scratch", None
        except Exception as exc:  # retain a reliable benchmark if prior code is unavailable/incompatible
            fallback_reason = f"Month 2 RF import failed: {type(exc).__name__}: {exc}"
    else:
        fallback_reason = "Month 2 trees.py not found; used scikit-learn mirror"
    model = SklearnRandomForestClassifier(
        n_estimators=40, max_depth=6, min_samples_leaf=20,
        max_features="sqrt", random_state=42, n_jobs=-1,
    )
    return model, "sklearn_mirror_month2_settings", fallback_reason


def _make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    dataset = TensorDataset(
        torch.as_tensor(X, dtype=torch.float32),
        torch.as_tensor(y, dtype=torch.float32),
    )
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      generator=generator, num_workers=0, pin_memory=False)


def _fit_torch_binary(model: nn.Module, X_train: np.ndarray, y_train: np.ndarray,
                      X_val: np.ndarray, y_val: np.ndarray, *, epochs: int,
                      batch_size: int, seed: int, device: torch.device,
                      checkpoint_path: Path) -> tuple[Trainer, list[dict[str, float]]]:
    train_loader = _make_loader(X_train, y_train, batch_size, True, seed)
    val_loader = _make_loader(X_val, y_val, batch_size, False, seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    trainer = Trainer(model, optimizer, nn.BCEWithLogitsLoss(), device=device, grad_clip_norm=1.0)
    history = trainer.fit(train_loader, val_loader, epochs=epochs, patience=5,
                          checkpoint_path=checkpoint_path)
    return trainer, history


def _predict_torch_probabilities(model: nn.Module, X: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(torch.as_tensor(X, dtype=torch.float32, device=device))
        probabilities = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
    return probabilities.astype(float)


def _save_training_curves(histories: dict[str, list[dict[str, float]]], path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(histories), figsize=(6 * len(histories), 4), squeeze=False)
    for ax, (name, history) in zip(axes[0], histories.items()):
        epochs = [row["epoch"] for row in history]
        ax.plot(epochs, [row["train_loss"] for row in history], label="train")
        ax.plot(epochs, [row["val_loss"] for row in history], label="validation")
        ax.set_title(name)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("BCE loss")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def run_churn_pipeline(
    df: pd.DataFrame | None = None,
    out_dir: str | Path | None = None,
    repo_root: str | Path | None = None,
    data_path: str | Path | None = None,
    epochs: int = 15,
    batch_size: int = 64,
    seed: int = 42,
    device: str = "auto",
) -> dict:
    """Train all models on one split and save a reproducible value-engineering report."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be >= 1")
    root = Path(repo_root).resolve() if repo_root is not None else _repo_root()
    data = df.copy() if df is not None else load_churn_data(root, csv_path=data_path)
    data = data.reset_index(drop=True)
    X, y, feature_names = engineer_features(data)
    fees = data["monthly_fee"].to_numpy(dtype=float)
    indices = stratified_indices(y, seed=seed)
    tr, va, te = indices["train"], indices["validation"], indices["test"]

    # Fit both normalizers on training customers only. Sequence statistics pool train rows/time.
    x_mean, x_scale = fit_standardizer(X[tr])
    X_scaled = transform_standardizer(X, x_mean, x_scale)
    sequences = synthesize_usage_sequences(data, time_steps=12, seed=seed)
    seq_train_flat = sequences[tr].reshape(-1, sequences.shape[-1])
    seq_mean, seq_scale = fit_standardizer(seq_train_flat)
    sequences_scaled = transform_standardizer(
        sequences.reshape(-1, sequences.shape[-1]), seq_mean, seq_scale
    ).reshape(sequences.shape).astype(np.float32)

    selected_device = resolve_device(device)
    output = Path(out_dir) if out_dir is not None else Path(__file__).resolve().parents[1] / "outputs"
    output.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)

    print("=== Month 3 — PyTorch Deep Learning Churn Benchmark ===")
    print(f"Loaded {len(data):,} customers | churn rate={y.mean():.3f}")
    print(f"Split: train={len(tr)} validation={len(va)} test={len(te)} | device={selected_device}")
    print(f"Static features ({len(feature_names)}): {feature_names}")

    results: dict[str, dict] = {}
    histories: dict[str, list[dict[str, float]]] = {}
    training_summary: dict[str, dict] = {}

    # Month 1 rule baseline — same fixed test customers as every other model.
    test_frame = data.iloc[te]
    rule_pred = ((test_frame["support_tickets"].to_numpy() >= 3) &
                 (test_frame["last_login_days_ago"].to_numpy() >= 20)).astype(int)
    results["month1_rule_baseline"] = evaluate_hard_predictions(
        "month1_rule_baseline", y[te], rule_pred, fees[te]
    )

    # Month 2 Random Forest reference. Prefer the user's Month 2 from-scratch implementation.
    forest, forest_source, forest_fallback_reason = _build_reference_forest(root)
    start = time.perf_counter()
    forest.fit(X[tr], y[tr])
    forest_fit_seconds = time.perf_counter() - start
    forest_val_raw = np.asarray(forest.predict_proba(X[va]), dtype=float)
    forest_test_raw = np.asarray(forest.predict_proba(X[te]), dtype=float)
    # Month 2's custom tree returns P(class=1) as [N]; sklearn returns [N, 2].
    forest_val = forest_val_raw[:, 1] if forest_val_raw.ndim == 2 else forest_val_raw.reshape(-1)
    forest_test = forest_test_raw[:, 1] if forest_test_raw.ndim == 2 else forest_test_raw.reshape(-1)
    forest_threshold = optimize_business_threshold(y[va], forest_val, fees[va])
    results["month2_random_forest"] = evaluate_probabilities(
        "month2_random_forest", y[te], forest_test, fees[te], forest_threshold["threshold"]
    )
    results["month2_random_forest"]["validation_optimized_threshold"] = forest_threshold["threshold"]
    training_summary["month2_random_forest"] = {
        "fit_seconds": round(forest_fit_seconds, 3), "implementation": forest_source,
        "fallback_reason": forest_fallback_reason,
    }

    # Month 3 MLP on the same 11 Month 2 features.
    seed_everything(seed + 1)
    mlp = build_mlp(input_dim=X.shape[1])
    mlp_trainer, mlp_history = _fit_torch_binary(
        mlp, X_scaled[tr], y[tr], X_scaled[va], y[va], epochs=epochs,
        batch_size=batch_size, seed=seed + 1, device=selected_device,
        checkpoint_path=output / "churn_mlp_best.pt",
    )
    histories["Month 3 MLP"] = mlp_history
    mlp_val = _predict_torch_probabilities(mlp_trainer.model, X_scaled[va], selected_device)
    mlp_test = _predict_torch_probabilities(mlp_trainer.model, X_scaled[te], selected_device)
    mlp_threshold = optimize_business_threshold(y[va], mlp_val, fees[va])
    results["month3_mlp"] = evaluate_probabilities(
        "month3_mlp", y[te], mlp_test, fees[te], mlp_threshold["threshold"]
    )
    results["month3_mlp"]["validation_optimized_threshold"] = mlp_threshold["threshold"]
    training_summary["month3_mlp"] = {
        "best_epoch": int(mlp_trainer.best_epoch_),
        "best_validation_loss": round(float(mlp_trainer.best_val_loss_), 6),
        "epochs_completed": len(mlp_history),
    }

    # Month 3 LSTM on simulated 12-step usage histories derived without using the target.
    seed_everything(seed + 2)
    lstm = build_lstm(input_size=sequences.shape[-1])
    lstm_trainer, lstm_history = _fit_torch_binary(
        lstm, sequences_scaled[tr], y[tr], sequences_scaled[va], y[va], epochs=epochs,
        batch_size=batch_size, seed=seed + 2, device=selected_device,
        checkpoint_path=output / "churn_lstm_best.pt",
    )
    histories["Month 3 LSTM (simulated history)"] = lstm_history
    lstm_val = _predict_torch_probabilities(lstm_trainer.model, sequences_scaled[va], selected_device)
    lstm_test = _predict_torch_probabilities(lstm_trainer.model, sequences_scaled[te], selected_device)
    lstm_threshold = optimize_business_threshold(y[va], lstm_val, fees[va])
    results["month3_lstm"] = evaluate_probabilities(
        "month3_lstm", y[te], lstm_test, fees[te], lstm_threshold["threshold"]
    )
    results["month3_lstm"]["validation_optimized_threshold"] = lstm_threshold["threshold"]
    training_summary["month3_lstm"] = {
        "best_epoch": int(lstm_trainer.best_epoch_),
        "best_validation_loss": round(float(lstm_trainer.best_val_loss_), 6),
        "epochs_completed": len(lstm_history),
        "input_note": "Synthetic 12-month sequence derived from Month 2 aggregate predictors; not observed telemetry.",
    }

    # All-positive sanity baseline.
    results["all_positive_baseline"] = {
        "model": "all_positive_baseline", "threshold": "always positive",
        "business_value": intervention_value(y[te], np.ones_like(y[te]), fees[te]),
    }

    eligible = {k: v for k, v in results.items() if k != "all_positive_baseline"}
    best_name = max(eligible, key=lambda name: eligible[name]["business_value"]["net_annual_benefit"])
    rule_net = results["month1_rule_baseline"]["business_value"]["net_annual_benefit"]
    forest_net = results["month2_random_forest"]["business_value"]["net_annual_benefit"]
    best_net = results[best_name]["business_value"]["net_annual_benefit"]

    # Save deployment-ready MLP state with the training-only scaler and validation threshold.
    torch.save({
        "model_state_dict": mlp_trainer.model.state_dict(),
        "input_dim": int(X.shape[1]), "hidden_dims": [64, 32], "dropout": 0.15,
        "feature_names": feature_names,
        "scaler_mean": torch.as_tensor(x_mean, dtype=torch.float32),
        "scaler_scale": torch.as_tensor(x_scale, dtype=torch.float32),
        "threshold": float(mlp_threshold["threshold"]),
        "seed": int(seed),
    }, output / "churn_mlp_inference.pt")
    torch.save({
        "model_state_dict": lstm_trainer.model.state_dict(),
        "input_size": int(sequences.shape[-1]), "time_steps": int(sequences.shape[1]),
        "scaler_mean": torch.as_tensor(seq_mean, dtype=torch.float32),
        "scaler_scale": torch.as_tensor(seq_scale, dtype=torch.float32),
        "threshold": float(lstm_threshold["threshold"]),
        "warning": "Synthetic sequence features; replace with real pre-cutoff time series before production use.",
    }, output / "churn_lstm_inference.pt")
    _save_training_curves(histories, output / "training_curves.png")

    report = {
        "month": 3,
        "title": "Deep Learning Systems — Churn Value Benchmark",
        "dataset": {
            "n_total": int(len(data)), "n_train": int(len(tr)),
            "n_validation": int(len(va)), "n_test": int(len(te)),
            "base_churn_rate": round(float(y.mean()), 4),
            "n_features": int(X.shape[1]), "features": feature_names,
            "sequence_shape_per_customer": [int(sequences.shape[1]), int(sequences.shape[2])],
        },
        "protocol": {
            "split": "stratified 60/20/20; seed-controlled",
            "scaling": "static and sequence scalers fitted on training partition only",
            "threshold_selection": "validation partition maximizes expected net annual benefit",
            "final_evaluation": "untouched test partition",
            "business_assumptions": {"intervention_cost_usd": 5.0, "retention_uplift_probability": 0.25},
            "sequence_data": "synthetic proxy generated from Month 2 aggregate predictors; not actual temporal logs",
        },
        "device": str(selected_device), "seed": int(seed), "epochs_requested": int(epochs),
        "batch_size": int(batch_size),
        "reference_forest": {"implementation": forest_source, "fallback_reason": forest_fallback_reason},
        "training": training_summary,
        "results": results,
        "best_model_by_test_net_benefit": best_name,
        "uplift_vs_month1_rule_net_benefit": round(float(best_net - rule_net), 2),
        "uplift_vs_month2_random_forest_net_benefit": round(float(best_net - forest_net), 2),
        "interpretation_warning": (
            "Do not assume the neural models should beat the Random Forest. The test report is descriptive; "
            "do not use test outcomes for further tuning. LSTM performance is based on simulated histories."
        ),
    }
    (output / "month3_value_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    rows = []
    for name, result in results.items():
        value = result.get("business_value", {})
        rows.append({
            "model": name, "roc_auc": result.get("roc_auc"),
            "average_precision": result.get("average_precision"),
            "precision": result.get("precision"), "recall": result.get("recall"),
            "net_annual_benefit": value.get("net_annual_benefit"),
            "roi_pct": value.get("roi_pct"),
        })
    pd.DataFrame(rows).sort_values("net_annual_benefit", ascending=False).to_csv(
        output / "model_comparison.csv", index=False
    )

    print("\nModel comparison (same untouched test customers)")
    print(f"{'Model':<24} {'AUC':>7} {'Precision':>10} {'Recall':>8} {'Net annual $':>14} {'ROI %':>9}")
    print("-" * 78)
    for name, result in results.items():
        value = result.get("business_value", {})
        auc = result.get("roc_auc")
        precision = result.get("precision")
        recall = result.get("recall")
        auc_text = f"{auc:7.3f}" if auc is not None else f"{'—':>7}"
        precision_text = f"{precision:10.3f}" if precision is not None else f"{'—':>10}"
        recall_text = f"{recall:8.3f}" if recall is not None else f"{'—':>8}"
        print(f"{name:<24} {auc_text} {precision_text} {recall_text} "
              f"{value.get('net_annual_benefit', float('nan')):>14,.0f} "
              f"{value.get('roi_pct', float('nan')):>9,.1f}")
    print(f"\nBest report model by test net benefit: {best_name}")
    print(f"Uplift vs Month 2 RF: ${best_net - forest_net:,.2f}")
    print(f"Saved report and artifacts to: {output}")
    return report
