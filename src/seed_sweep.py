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

from .select import SELECTION_REGIME, SELECTION_SPLIT

EXPERIMENT = "bank_marketing_taller1_seeds"
# Mirror the selection pool, so the variance measured is the variance of the decision that
# was actually made. Hard-coding a different split/regime here would measure the stability
# of a model nobody registered.
SPLIT = SELECTION_SPLIT
DROP_MACRO = SELECTION_REGIME == "nomacro"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    args = ap.parse_args()

    mlflow.set_tracking_uri(WRITE_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    rows = []
    regime = "nomacro" if DROP_MACRO else "full"
    with mlflow.start_run(run_name=f"seed_sweep__{SPLIT}__{regime}"):
        mlflow.set_tags({"purpose": "seed_sweep", "split_strategy": SPLIT,
                         "dataset_sha256": D.file_sha256()})
        mlflow.log_params({"seeds": str(args.seeds), "n_seeds": len(args.seeds)})

        for seed in args.seeds:
            # Re-split per seed. Under the stratified random protocol the partition is a
            # random draw, so holding it fixed would report estimator variance only and
            # understate how much the ranking can move -- visible as a std of exactly
            # 0.0000 for the deterministic lbfgs solvers.
            train, val, _, meta = D.build(strategy=SPLIT, seed=seed)
            X_tr, y_tr = D.xy(train, drop_macro=DROP_MACRO)
            X_va, y_va = D.xy(val, drop_macro=DROP_MACRO)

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
                        "val_f1": m["f1"],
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
                # F1 first: it is the selection metric, so its stability is what decides
                # whether the registered model won by a real margin or by one draw.
                f1_mean=("val_f1", "mean"),
                f1_std=("val_f1", "std"),
                f1_min=("val_f1", "min"),
                f1_max=("val_f1", "max"),
                lift_mean=("val_ap_lift", "mean"),
                lift_std=("val_ap_lift", "std"),
                roc_mean=("val_roc_auc", "mean"),
                gap_mean=("overfit_gap_ap", "mean"),
                gap_std=("overfit_gap_ap", "std"),
                n=("seed", "count"),
            )
            .sort_values("f1_mean", ascending=False)
        )
        for col in ("f1_mean", "f1_std", "f1_min", "f1_max", "lift_mean", "lift_std"):
            mlflow.log_metric(f"best_{col}", float(summary[col].iloc[0]))

        ARTIFACTS.mkdir(exist_ok=True)
        df.to_csv(ARTIFACTS / "seed_sweep_runs.csv", index=False)
        summary.to_csv(ARTIFACTS / "seed_sweep_summary.csv")
        mlflow.log_artifact(str(ARTIFACTS / "seed_sweep_summary.csv"))

    pd.set_option("display.width", 200)
    print("\n=== validation F1 (selection metric) by configuration, over seeds ===")
    print(summary.to_string(float_format=lambda v: f"{v:.4f}"))

    # The decision criterion, applied mechanically rather than by eye, on the metric that
    # actually chose the model.
    top2 = summary.index[:2]
    a, b = summary.loc[top2[0]], summary.loc[top2[1]]
    gap = a.f1_mean - b.f1_mean
    pooled = float(np.sqrt((a.f1_std**2 + b.f1_std**2) / 2))
    print(f"\ntop-2 by val F1: {top2[0]} vs {top2[1]}")
    print(f"  mean difference : {gap:.4f}")
    print(f"  pooled std      : {pooled:.4f}")
    print(f"  ranges overlap  : {not (a.f1_min > b.f1_max)}")
    if pooled:
        print(f"  separated by    : {gap / pooled:.2f} pooled std")


if __name__ == "__main__":
    main()
