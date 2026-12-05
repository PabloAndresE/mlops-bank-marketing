"""Train every candidate and log a complete MLflow run per configuration.

Each run carries, per the assignment's tracking requirements:
  name, hyperparameters, seed, dataset hash, validation metrics, timings, tags,
  evaluation artifacts, the fitted pipeline, a model signature and an input example.

Usage:
    python -m src.train --split temporal
    python -m src.train --split random      # leakage contrast
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import mlflow
import pandas as pd
import sklearn
from mlflow.models import infer_signature

from . import data as D
from . import metrics as M
from .pipeline import build_pipeline, model_zoo

ARTIFACTS = Path("artifacts")
TRACKING_URI = "sqlite:///mlruns.db"


def run_all(
    split_strategy: str, seed: int, experiment: str, drop_macro: bool = False
) -> pd.DataFrame:
    regime = "nomacro" if drop_macro else "full"
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(experiment)

    train, val, test, meta = D.build(strategy=split_strategy, seed=seed)
    ARTIFACTS.mkdir(exist_ok=True)
    meta_path = ARTIFACTS / f"dataset_meta_{split_strategy}_{regime}.json"
    meta.to_json(meta_path)
    print(json.dumps(meta.__dict__, indent=2))

    X_tr, y_tr = D.xy(train, drop_macro=drop_macro)
    X_va, y_va = D.xy(val, drop_macro=drop_macro)

    rows = []
    for name, cfg in model_zoo(seed).items():
        run_name = f"{name}__{split_strategy}__{regime}"
        with mlflow.start_run(run_name=run_name) as run:
            pipe = build_pipeline(
                cfg["estimator"], scale=cfg["scale"], drop_macro=drop_macro
            )

            t0 = time.perf_counter()
            pipe.fit(X_tr, y_tr)
            fit_s = time.perf_counter() - t0

            t0 = time.perf_counter()
            scores = pipe.predict_proba(X_va)[:, 1]
            predict_s = time.perf_counter() - t0

            val_metrics = M.compute(y_va, scores)
            train_metrics = M.compute(y_tr, pipe.predict_proba(X_tr)[:, 1])

            mlflow.log_params(
                {
                    "model_family": cfg["family"],
                    "estimator_class": type(cfg["estimator"]).__name__,
                    "scaling": cfg["scale"],
                    "seed": seed,
                    "split_strategy": split_strategy,
                    "feature_regime": regime,
                    "n_features_in": len(D.feature_names(drop_macro)),
                    # Parameters of the estimator itself, prefixed to stay readable in
                    # the MLflow comparison view.
                    **{f"clf__{k}": v for k, v in cfg["estimator"].get_params().items()},
                }
            )
            mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})
            mlflow.log_metrics({f"train_{k}": v for k, v in train_metrics.items()})
            mlflow.log_metrics(
                {
                    "fit_seconds": fit_s,
                    "predict_seconds": predict_s,
                    "predict_ms_per_1k_rows": 1000 * predict_s / len(X_va) * 1000,
                    # Generalization gap on the primary metric: the number that tells us
                    # whether extra capacity bought anything.
                    "overfit_gap_ap": train_metrics["average_precision"]
                                      - val_metrics["average_precision"],
                    "n_features_out": pipe.named_steps["prep"]
                                      .transform(X_va.head(5)).shape[1],
                }
            )
            mlflow.set_tags(
                {
                    "dataset": "uci_bank_marketing_additional_full",
                    "dataset_sha256": meta.sha256,
                    "split_strategy": split_strategy,
                    "feature_regime": regime,
                    "target_leakage_controls": "duration_dropped;fit_on_train_only;dedup_before_split",
                    "primary_metric": "average_precision",
                    "model_family": cfg["family"],
                    "notes": cfg["notes"],
                    "sklearn_version": sklearn.__version__,
                    "python_version": platform.python_version(),
                    "author": "Pablo Encalada",
                }
            )

            art_dir = ARTIFACTS / run_name
            for p in M.evaluation_artifacts(y_va, scores, art_dir, prefix="val"):
                mlflow.log_artifact(str(p), artifact_path="evaluation")
            mlflow.log_artifact(str(meta_path), artifact_path="dataset")

            # Signature + input example make the saved model self-describing, which is
            # what the week-2 FastAPI service will read its request schema from.
            input_example = X_va.head(5)
            signature = infer_signature(input_example, pipe.predict_proba(input_example))
            mlflow.sklearn.log_model(
                pipe,
                name="pipeline",
                signature=signature,
                input_example=input_example,
                # MLflow 3.x defaults to the skops serializer, which refuses to persist
                # numpy.dtype objects carried by ColumnTransformer/SimpleImputer. The
                # pickle-family format round-trips the whole Pipeline; we control the
                # artifact store, so the usual skops threat model does not apply.
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            )

            rows.append(
                {
                    "run_id": run.info.run_id,
                    "run_name": run_name,
                    "family": cfg["family"],
                    "split": split_strategy,
                    "feature_regime": regime,
                    "fit_seconds": round(fit_s, 3),
                    "predict_seconds": round(predict_s, 4),
                    **{f"val_{k}": v for k, v in val_metrics.items()},
                    "overfit_gap_ap": train_metrics["average_precision"]
                                      - val_metrics["average_precision"],
                }
            )
            print(f"  {run_name:34s} val_AP={val_metrics['average_precision']:.4f} "
                  f"lift={val_metrics['ap_lift_over_prevalence']:.2f}x "
                  f"roc={val_metrics['roc_auc']:.4f} fit={fit_s:.1f}s")

    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="temporal", choices=["temporal", "random"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--experiment", default="bank_marketing_taller1")
    ap.add_argument(
        "--drop-macro", action="store_true",
        help="Ablation: train without the macroeconomic indicators.",
    )
    args = ap.parse_args()

    df = run_all(args.split, args.seed, args.experiment, drop_macro=args.drop_macro)
    regime = "nomacro" if args.drop_macro else "full"
    out = ARTIFACTS / f"runs_{args.split}_{regime}.csv"
    df.sort_values("val_average_precision", ascending=False).to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
