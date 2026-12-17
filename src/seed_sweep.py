"""Seed replication for the selection decision.

The comparison table ranks candidates on a single seed. This script re-runs the selection
pool across several seeds to establish whether the ordering is a real effect or noise.

Logs to a SEPARATE experiment so the replicate runs cannot contaminate the main comparison
table that `src.select` builds.

Usage:
    python -m src.seed_sweep --seeds 42 43 44 45 46
"""

from __future__ import annotations

import argparse
import time

import mlflow
import numpy as np
import pandas as pd

from . import data as D
from . import metrics as M
from .pipeline import build_pipeline, model_zoo
from .train import ARTIFACTS, WRITE_TRACKING_URI

EXPERIMENT = "bank_marketing_taller1_seeds"
SPLIT = "temporal"
DROP_MACRO = True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    args = ap.parse_args()

    mlflow.set_tracking_uri(WRITE_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    # The temporal split is deterministic (by position), so it does not move with the
    # seed. The variance measured here is therefore TRAINING variance only — it does not
    # capture sampling variance of the data, which would need a rolling-origin scheme.
    train, val, _, meta = D.build(strategy=SPLIT)
    X_tr, y_tr = D.xy(train, drop_macro=DROP_MACRO)
    X_va, y_va = D.xy(val, drop_macro=DROP_MACRO)

    rows = []
    with mlflow.start_run(run_name=f"seed_sweep__{SPLIT}__nomacro"):
        mlflow.set_tags({"purpose": "seed_sweep", "split_strategy": SPLIT,
                         "dataset_sha256": meta.sha256})
        mlflow.log_params({"seeds": str(args.seeds), "n_seeds": len(args.seeds)})

        for seed in args.seeds:
            for name, cfg in model_zoo(seed).items():
                if cfg["family"] == "baseline":
                    continue
                with mlflow.start_run(run_name=f"{name}__seed{seed}", nested=True):
                    pipe = build_pipeline(cfg["estimator"], scale=cfg["scale"],
                                          drop_macro=DROP_MACRO)
                    t0 = time.perf_counter()
                    pipe.fit(X_tr, y_tr)
                    fit_s = time.perf_counter() - t0

                    scores = pipe.predict_proba(X_va)[:, 1]
                    m = M.compute(y_va, scores)
                    train_ap = M.compute(y_tr, pipe.predict_proba(X_tr)[:, 1])[
                        "average_precision"
                    ]

                    mlflow.log_params({"seed": seed, "config": name,
                                       "model_family": cfg["family"]})
                    mlflow.log_metrics({f"val_{k}": v for k, v in m.items()})
                    mlflow.log_metrics({
                        "fit_seconds": fit_s,
                        "overfit_gap_ap": train_ap - m["average_precision"],
                    })
                    mlflow.set_tags({"purpose": "seed_replicate", "config": name})

                    rows.append({
                        "config": name, "seed": seed, "family": cfg["family"],
                        "val_ap_lift": m["ap_lift_over_prevalence"],
                        "val_roc_auc": m["roc_auc"],
                        "val_recall_at_10pct": m["recall_at_10pct"],
                        "overfit_gap_ap": train_ap - m["average_precision"],
                        "fit_seconds": fit_s,
                    })
            print(f"seed {seed} done")

        df = pd.DataFrame(rows)
        summary = (
            df.groupby("config")
            .agg(
                lift_mean=("val_ap_lift", "mean"),
                lift_std=("val_ap_lift", "std"),
                lift_min=("val_ap_lift", "min"),
                lift_max=("val_ap_lift", "max"),
                roc_mean=("val_roc_auc", "mean"),
                roc_std=("val_roc_auc", "std"),
                gap_mean=("overfit_gap_ap", "mean"),
                gap_std=("overfit_gap_ap", "std"),
                n=("seed", "count"),
            )
            .sort_values("lift_mean", ascending=False)
        )
        for col in ("lift_mean", "lift_std", "lift_min", "lift_max"):
            mlflow.log_metric(f"best_{col}", float(summary[col].iloc[0]))

        ARTIFACTS.mkdir(exist_ok=True)
        df.to_csv(ARTIFACTS / "seed_sweep_runs.csv", index=False)
        summary.to_csv(ARTIFACTS / "seed_sweep_summary.csv")
        mlflow.log_artifact(str(ARTIFACTS / "seed_sweep_summary.csv"))

    pd.set_option("display.width", 200)
    print("\n=== validation AP lift over prevalence, by configuration ===")
    print(summary.to_string(float_format=lambda v: f"{v:.4f}"))

    # The decision criterion, applied mechanically rather than by eye.
    top2 = summary.index[:2]
    a, b = summary.loc[top2[0]], summary.loc[top2[1]]
    gap = a.lift_mean - b.lift_mean
    pooled = float(np.sqrt((a.lift_std**2 + b.lift_std**2) / 2))
    print(f"\ntop-2: {top2[0]} vs {top2[1]}")
    print(f"  mean difference : {gap:.4f}")
    print(f"  pooled std      : {pooled:.4f}")
    print(f"  ranges overlap  : {not (a.lift_min > b.lift_max)}")
    print(f"  separated by    : {gap / pooled:.2f} pooled std" if pooled else "")


if __name__ == "__main__":
    main()
