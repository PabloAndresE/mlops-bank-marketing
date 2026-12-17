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
import os
import platform
import time
import uuid
from pathlib import Path

import mlflow
import pandas as pd
import sklearn
from mlflow.models import infer_signature

from . import data as D
from . import metrics as M
from .pipeline import build_pipeline, model_zoo

ARTIFACTS = Path("artifacts")
EXPORTS = Path("exports")

# Follows the course convention: point MLFLOW_TRACKING_URI at a shared server and the
# same code logs there instead. Falls back to a local sqlite backend so the repo is
# runnable with no server up.
#
# Writing and reading resolve differently, and conflating them corrupts the committed
# record: with the fallback applied to training, deleting mlruns.db for a clean re-run
# made the sweep write INTO mlflow_tracking.db, interleaving new runs with the committed
# ones. The portable copy is a read-only artifact; training always writes to the live
# backend.
WRITE_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlruns.db")


def _read_tracking_uri() -> str:
    """Where to READ the registry from.

    On a fresh clone `mlruns.db` is gitignored and absent, so the registry looks empty.
    `mlflow_tracking.db` is the committed portable copy, and resolving to it lets
    `models:/bank-marketing-propensity@champion` be looked up without retraining.
    """
    env = os.getenv("MLFLOW_TRACKING_URI")
    if env:
        return env
    if Path("mlruns.db").exists():
        return "sqlite:///mlruns.db"
    if Path("mlflow_tracking.db").exists():
        return "sqlite:///mlflow_tracking.db"
    return "sqlite:///mlruns.db"


# Kept as the module-level name the read-side modules import.
TRACKING_URI = _read_tracking_uri()


def run_all(
    split_strategy: str, seed: int, experiment: str, drop_macro: bool = False
) -> pd.DataFrame:
    regime = "nomacro" if drop_macro else "full"
    mlflow.set_tracking_uri(WRITE_TRACKING_URI)
    mlflow.set_experiment(experiment)

    session_id = uuid.uuid4().hex
    train, val, test, meta = D.build(strategy=split_strategy, seed=seed)
    ARTIFACTS.mkdir(exist_ok=True)
    meta_path = ARTIFACTS / f"dataset_meta_{split_strategy}_{regime}.json"
    meta.to_json(meta_path)
    print(json.dumps(meta.__dict__, indent=2))

    X_tr, y_tr = D.xy(train, drop_macro=drop_macro)
    X_va, y_va = D.xy(val, drop_macro=drop_macro)

    rows = []
    # One parent run per (split, regime) cell groups its 7 candidates, so the 2x2 design
    # is navigable in the UI instead of 28 flat rows.
    parent_name = f"sweep__{split_strategy}__{regime}"
    with mlflow.start_run(run_name=parent_name) as parent:
        mlflow.set_tags(
            {
                "session_id": session_id,
                "purpose": "sweep",
                "split_strategy": split_strategy,
                "feature_regime": regime,
                "dataset_sha256": meta.sha256,
            }
        )
        mlflow.log_params(
            {
                "split_strategy": split_strategy,
                "feature_regime": regime,
                "seed": seed,
                "n_candidates": len(model_zoo(seed)),
            }
        )
        rows = _run_candidates(
            model_zoo(seed), X_tr, y_tr, X_va, y_va, meta, meta_path,
            split_strategy, regime, seed, session_id, drop_macro,
        )
        mlflow.log_metric("best_val_ap_lift",
                          max(r["val_ap_lift_over_prevalence"] for r in rows))
    return pd.DataFrame(rows)


def _run_candidates(
    zoo, X_tr, y_tr, X_va, y_va, meta, meta_path,
    split_strategy, regime, seed, session_id, drop_macro,
):
    rows = []
    for name, cfg in zoo.items():
        run_name = f"{name}__{split_strategy}__{regime}"
        with mlflow.start_run(run_name=run_name, nested=True) as run:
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
                    # Course convention: lets a whole sweep be filtered in one query,
                    # e.g. tags.session_id = '...' AND tags.purpose = 'candidate'
                    "session_id": session_id,
                    "purpose": "candidate" if cfg["family"] != "baseline" else "baseline",
                }
            )

            # MLflow's native dataset tracking: richer than a hash tag, because the UI
            # can then group runs by the exact input they consumed.
            mlflow.log_input(
                mlflow.data.from_pandas(
                    X_tr.assign(**{D.TARGET: y_tr}),
                    name=f"bank-marketing-train-{split_strategy}-{regime}",
                    targets=D.TARGET,
                    digest=meta.sha256[:16],
                ),
                context="training",
            )
            mlflow.log_input(
                mlflow.data.from_pandas(
                    X_va.assign(**{D.TARGET: y_va}),
                    name=f"bank-marketing-val-{split_strategy}-{regime}",
                    targets=D.TARGET,
                    digest=meta.sha256[:16],
                ),
                context="validation",
            )

            mlflow.log_dict(
                {c: str(t) for c, t in X_tr.dtypes.items()}, "schema.json"
            )

            art_dir = ARTIFACTS / run_name
            for p in M.evaluation_artifacts(y_va, scores, art_dir, prefix="val"):
                mlflow.log_artifact(str(p), artifact_path="evaluation")
            mlflow.log_artifact(str(meta_path), artifact_path="dataset")

            # Signature + input example make the saved model self-describing, which is
            # what the week-2 FastAPI service will read its request schema from.
            input_example = X_va.head(5)
            signature = infer_signature(input_example, pipe.predict_proba(input_example))
            model_info = mlflow.sklearn.log_model(
                pipe,
                name="pipeline",
                signature=signature,
                input_example=input_example,
                # MLflow 3.x defaults to the skops serializer, which refuses to persist
                # the numpy.dtype objects carried by ColumnTransformer/SimpleImputer.
                # Same choice and rationale as course notebook 05: cloudpickle avoids
                # skops' trusted-type lists differing across algorithms and versions.
                # It can execute code on load, so only load artifacts you produced.
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            )
            # In MLflow 3.x, `name=` registers a *logged model* addressed as
            # `models:/m-<id>`; it is NOT an artifact under `runs:/<run_id>/pipeline`,
            # and loading from that older URI raises "No such artifact: 'MLmodel'".
            # Recording the real URI on the run keeps selection independent of which
            # convention the installed MLflow uses.
            mlflow.set_tag("logged_model_uri", model_info.model_uri)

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

    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="random", choices=["random", "temporal"])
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
