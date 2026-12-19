"""End-to-end churn pipeline — the orchestrator."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import _paths  # noqa: F401
from .data import load_churn_data
from .features import engineer_features, FEATURE_NAMES
from .splits import stratified_three_way_split, fit_scaler
from .models import build_models
from .evaluate import evaluate_model, threshold_sweep, intervention_value
from metrics import roc_auc, average_precision  # from 03-metrics-evaluation


# ---------------------------------------------------------------------------
# TabularPipeline class — dataset-agnostic engine
# ---------------------------------------------------------------------------
class TabularPipeline:
    """Reusable pipeline: load → split → train → threshold-optimize → report.

    Swap `data_fn` + `features_fn` for a new dataset; the rest stays the same.
    """

    def __init__(
        self,
        data_fn,
        features_fn,
        models_factory,
        intervention_cost: float = 5.0,
        uplift: float = 0.25,
        seed: int = 42,
    ):
        self.data_fn = data_fn
        self.features_fn = features_fn
        self.models_factory = models_factory
        self.intervention_cost = intervention_cost
        self.uplift = uplift
        self.seed = seed

    def run(self) -> dict:
        df = self.data_fn()
        X, y, feat_names = self.features_fn(df)
        fees = df["monthly_fee"].to_numpy(dtype=float)

        splits = stratified_three_way_split(
            X, y, fees, train_frac=0.6, val_frac=0.2, seed=self.seed,
        )

        scaler = fit_scaler(splits["X_tr"])
        Xtr_s = scaler.transform(splits["X_tr"])
        Xva_s = scaler.transform(splits["X_va"])
        Xte_s = scaler.transform(splits["X_te"])

        factories = self.models_factory()
        results: dict[str, dict] = {}
        trained_models: dict[str, object] = {}

        for name, factory in factories.items():
            model = factory()
            needs_scale = name == "logistic_regression"
            Xtr = Xtr_s if needs_scale else splits["X_tr"]
            Xva = Xva_s if needs_scale else splits["X_va"]
            Xte = Xte_s if needs_scale else splits["X_te"]

            t0 = time.perf_counter()
            model.fit(Xtr, splits["y_tr"])
            t_fit = time.perf_counter() - t0

            val_scores = model.predict_proba(Xva)
            te_scores = model.predict_proba(Xte)

            opt = threshold_sweep(
                splits["y_va"], val_scores, splits["f_va"],
                self.intervention_cost, self.uplift,
            )
            best_t = opt["threshold"]

            report = evaluate_model(
                name, splits["y_te"], te_scores, splits["f_te"],
                threshold=best_t,
                intervention_cost=self.intervention_cost,
                uplift=self.uplift,
            )
            report["fit_seconds"] = round(t_fit, 3)
            report["val_optimized_threshold"] = round(best_t, 4)
            results[name] = report
            trained_models[name] = (model, needs_scale)

        # --- Month 1 rule baseline -------------------------------------
        df_test = df.iloc[splits["idx_te"]].reset_index(drop=True)
        rule_pred = (
            (df_test["support_tickets"] >= 3)
            & (df_test["last_login_days_ago"] >= 20)
        ).astype(int).to_numpy()
        rule_bv = intervention_value(
            splits["y_te"], rule_pred, splits["f_te"],
            self.intervention_cost, self.uplift,
        )
        results["month1_rule_baseline"] = {
            "model": "month1_rule_baseline",
            "threshold": "N/A (heuristic)",
            "roc_auc": round(roc_auc(splits["y_te"], rule_pred.astype(float)), 4),
            "average_precision": round(
                average_precision(splits["y_te"], rule_pred.astype(float)), 4,
            ),
            "accuracy": round(float((rule_pred == splits["y_te"]).mean()), 4),
            "precision": round(float(
                rule_pred[splits["y_te"] == 1].sum() / max(rule_pred.sum(), 1),
            ), 4),
            "recall": round(float(rule_pred[splits["y_te"] == 1].mean()), 4),
            "business_value": rule_bv,
        }

        # --- All-positive baseline --------------------------------------
        all_pos_bv = intervention_value(
            splits["y_te"], np.ones_like(splits["y_te"]), splits["f_te"],
            self.intervention_cost, self.uplift,
        )
        results["all_positive_baseline"] = {
            "model": "all_positive_baseline",
            "business_value": all_pos_bv,
        }

        # --- Pick winner -------------------------------------------------
        candidates = {k: v for k, v in results.items() if k != "all_positive_baseline"}
        best_name = max(
            candidates,
            key=lambda k: candidates[k]["business_value"]["net_annual_benefit"],
        )
        rule_net = results["month1_rule_baseline"]["business_value"]["net_annual_benefit"]
        best_net = results[best_name]["business_value"]["net_annual_benefit"]

        # --- Feature importances (if available) -------------------------
        feature_importance = None
        rf_factory = factories.get("random_forest")
        if rf_factory is not None:
            rf_model = trained_models["random_forest"][0]
            if hasattr(rf_model, "feature_importances_"):
                fi = rf_model.feature_importances_()
                feature_importance = [
                    {"feature": FEATURE_NAMES[i], "importance": round(float(fi[i]), 4)}
                    for i in np.argsort(-fi)
                ]

        return {
            "dataset": {
                "n_total": int(len(df)),
                "n_train": int(len(splits["y_tr"])),
                "n_val": int(len(splits["y_va"])),
                "n_test": int(len(splits["y_te"])),
                "base_churn_rate": round(float(df["churned"].mean()), 4),
                "features": feat_names,
            },
            "results": results,
            "best_model": best_name,
            "uplift_vs_month1_rule_net_benefit": round(best_net - rule_net, 2),
            "feature_importance": feature_importance,
        }


# ---------------------------------------------------------------------------
# Concrete churn pipeline entrypoint
# ---------------------------------------------------------------------------
def run_churn_pipeline(out_dir: str | Path | None = None) -> dict:
    """Convenience wrapper running the churn case with full reporting."""
    pipe = TabularPipeline(
        data_fn=load_churn_data,
        features_fn=engineer_features,
        models_factory=build_models,
    )

    print("═══ Month 2 — Churn Predictive Model ═══\n")
    report = pipe.run()

    # --- Pretty print ------------------------------------------------
    d = report["dataset"]
    print(f"Loaded {d['n_total']:,} rows | base churn: {d['base_churn_rate']:.3f}")
    print(f"Split: train={d['n_train']} val={d['n_val']} test={d['n_test']}")
    print(f"Features ({len(d['features'])}): {d['features']}\n")

    print(f"{'Model':<22} {'AUC':>6} {'Prec':>6} {'Recall':>7} {'Net $':>12} {'ROI %':>8}")
    print("─" * 66)
    for name, r in report["results"].items():
        bv = r["business_value"]
        print(
            f"{name:<22} "
            f"{r.get('roc_auc', float('nan')):>6.3f} "
            f"{r.get('precision', float('nan')):>6.3f} "
            f"{r.get('recall', float('nan')):>7.3f} "
            f"{bv['net_annual_benefit']:>12,.0f} "
            f"{bv['roi_pct']:>8,.0f}"
        )
    print("─" * 66)

    best = report["best_model"]
    uplift = report["uplift_vs_month1_rule_net_benefit"]
    print(f"\n🏆 Best model: {best}")
    print(f"   Net annual benefit uplift vs Month 1 rule: ${uplift:,.2f}")

    if report["feature_importance"]:
        print("\nTop RF feature importances:")
        for row in report["feature_importance"][:5]:
            print(f"   {row['feature']:<22} {row['importance']:.4f}")

    # --- Persist outputs ---------------------------------------------
    out_path = Path(out_dir) if out_dir else Path(__file__).resolve().parents[1] / "outputs"
    out_path.mkdir(parents=True, exist_ok=True)

    (out_path / "month2_value_report.json").write_text(json.dumps(report, indent=2))

    # Comparison CSV
    rows = []
    for name, r in report["results"].items():
        bv = r["business_value"]
        rows.append({
            "model": name,
            "roc_auc": r.get("roc_auc"),
            "precision": r.get("precision"),
            "recall": r.get("recall"),
            "net_annual_benefit": bv["net_annual_benefit"],
            "roi_pct": bv["roi_pct"],
        })
    pd.DataFrame(rows).sort_values("net_annual_benefit", ascending=False).to_csv(
        out_path / "model_comparison.csv", index=False,
    )

    print(f"\n✅ Report saved: {out_path / 'month2_value_report.json'}")
    print(f"✅ Comparison saved: {out_path / 'model_comparison.csv'}")

    return report