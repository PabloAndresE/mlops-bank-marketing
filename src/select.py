"""Compare runs through the MLflow API, select a candidate, evaluate it on the held-out
test split and register it.

The selected model is NOT refitted. It is pulled back out of MLflow exactly as it was
logged and scored on test once, which is both the honest protocol and a live rehearsal of
the week-2 retrieval path.

Usage:
    python -m src.select
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from . import data as D
from . import metrics as M
from .train import ARTIFACTS, EXPORTS, WRITE_TRACKING_URI

EXPERIMENT = "bank_marketing_taller1"
REGISTERED_NAME = "bank-marketing-propensity"

# Fixed before looking at test: the candidate is chosen on VALIDATION only, following the
# protocol taught in the course -- stratified random split, all features except the leaky
# `duration`, ranked by F1 at the 0.5 threshold.
#
# The temporal split and the PR-AUC lift remain computed and reported for every run as a
# measured contrast (see the comparison table and DECISIONS.md), but they no longer decide
# which model is registered.
SELECTION_SPLIT = "random"
SELECTION_REGIME = "full"
SELECTION_METRIC = "metrics.val_f1"


def fetch_runs() -> pd.DataFrame:
    mlflow.set_tracking_uri(WRITE_TRACKING_URI)
    client = MlflowClient()
    exp = client.get_experiment_by_name(EXPERIMENT)
    if exp is None:
        raise RuntimeError(f"experiment {EXPERIMENT!r} not found — run src.train first")

    # Exclude the parent sweep runs: they carry no candidate metrics and would show up
    # as blank rows in the comparison table.
    df = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        filter_string="attributes.status = 'FINISHED' AND tags.purpose != 'sweep'",
        max_results=1000,
    )
    keep = [
        "run_id", "tags.mlflow.runName", "params.split_strategy",
        "params.feature_regime", "params.model_family", "params.estimator_class",
        "metrics.val_f1", "metrics.val_precision", "metrics.val_recall",
        "metrics.val_average_precision", "metrics.val_ap_lift_over_prevalence",
        "metrics.val_roc_auc", "metrics.val_recall_at_10pct", "metrics.val_brier",
        "metrics.overfit_gap_ap", "metrics.fit_seconds", "metrics.predict_seconds",
        "metrics.n_features_out",
    ]
    df = df[[c for c in keep if c in df.columns]].copy()
    df.columns = [c.replace("metrics.", "").replace("params.", "")
                  .replace("tags.mlflow.runName", "run_name") for c in df.columns]
    return df


SORT_KEY = SELECTION_METRIC.replace("metrics.", "")


def comparison_table(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(
        ["split_strategy", "feature_regime", SORT_KEY],
        ascending=[True, True, False],
    ).reset_index(drop=True)


def select(df: pd.DataFrame) -> pd.Series:
    pool = df[
        (df.split_strategy == SELECTION_SPLIT)
        & (df.feature_regime == SELECTION_REGIME)
        & (df.model_family != "baseline")
    ]
    if pool.empty:
        raise RuntimeError("no candidate runs under the selection protocol")
    return pool.sort_values(SORT_KEY, ascending=False).iloc[0]


def main() -> None:
    mlflow.set_tracking_uri(WRITE_TRACKING_URI)
    runs = fetch_runs()
    table = comparison_table(runs)
    ARTIFACTS.mkdir(exist_ok=True)
    table.to_csv(ARTIFACTS / "comparison_all_runs.csv", index=False)

    print(f"{len(runs)} runs logged\n")
    shown = ["run_name", "val_f1", "val_precision", "val_recall", "val_roc_auc",
             "val_ap_lift_over_prevalence", "overfit_gap_ap", "fit_seconds"]
    print(table[[c for c in shown if c in table.columns]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    best = select(runs)
    print(f"\nSELECTED: {best.run_name}  (run_id={best.run_id})")

    # --- retrieval: load the logged pipeline, do not refit -----------------------
    # Written by train.py: `models:/m-<id>` under MLflow 3.x. Falling back to the legacy
    # `runs:/<id>/pipeline` keeps older runs loadable.
    client = MlflowClient()
    model_uri = client.get_run(best.run_id).data.tags.get(
        "logged_model_uri", f"runs:/{best.run_id}/pipeline"
    )
    pipe = mlflow.sklearn.load_model(model_uri)

    # "full" keeps the macro features (euribor3m, nr.employed, ...). `duration` is dropped
    # in every regime: it is only known after the call ends, so using it would be leakage.
    drop_macro = SELECTION_REGIME == "nomacro"
    _, _, test, meta = D.build(strategy=SELECTION_SPLIT)
    X_te, y_te = D.xy(test, drop_macro=drop_macro)

    scores = pipe.predict_proba(X_te)[:, 1]
    test_metrics = M.compute(y_te, scores)

    print("\n--- HELD-OUT TEST (scored once, model not refitted) ---")
    for k, v in test_metrics.items():
        print(f"  test_{k:26s} {v:.4f}")

    with mlflow.start_run(run_id=best.run_id):
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        art = ARTIFACTS / "final_evaluation"
        for p in M.evaluation_artifacts(y_te, scores, art, prefix="test"):
            mlflow.log_artifact(str(p), artifact_path="final_evaluation")
        mlflow.set_tag("selected_candidate", "true")
        mlflow.set_tag("selection_rule",
                       f"max {SELECTION_METRIC} within "
                       f"split={SELECTION_SPLIT}, regime={SELECTION_REGIME}")

    result = mlflow.register_model(model_uri=model_uri, name=REGISTERED_NAME)
    client = MlflowClient()
    client.set_registered_model_alias(REGISTERED_NAME, "champion", result.version)
    print(f"\nregistered {REGISTERED_NAME} v{result.version} (alias: champion)")

    # --- export the contract the FastAPI service will be built against ----------
    schema = {
        "registered_model": REGISTERED_NAME,
        "version": int(result.version),
        "alias": "champion",
        "model_uri": f"models:/{REGISTERED_NAME}@champion",
        "source_run_id": best.run_id,
        "source_run_name": best.run_name,
        "dataset_sha256": meta.sha256,
        "split_strategy": SELECTION_SPLIT,
        "feature_regime": SELECTION_REGIME,
        "primary_metric": "average_precision",
        "selection_rule": f"max val AP lift within {SELECTION_SPLIT}/{SELECTION_REGIME}",
        "validation_metrics": {
            "ap_lift_over_prevalence": float(best.val_ap_lift_over_prevalence),
            "average_precision": float(best.val_average_precision),
            "roc_auc": float(best.val_roc_auc),
        },
        "test_metrics": test_metrics,
        "input_features": {
            "categorical": D.feature_sets(drop_macro)[0],
            "numeric": D.feature_sets(drop_macro)[1],
            "binary": D.feature_sets(drop_macro)[2],
        },
        "dtypes": {c: str(t) for c, t in X_te.dtypes.items()},
        "categorical_levels": {
            c: sorted(x for x in X_te[c].dropna().unique())
            for c in D.feature_sets(drop_macro)[0]
        },
        "output": {
            "predict_proba": "[P(no), P(yes)] — use column 1",
            "note": "Scores are rank-calibrated at best; see Limitations in README.",
        },
    }
    out = ARTIFACTS / "serving_schema.json"
    out.write_text(json.dumps(schema, indent=2), encoding="utf-8")
    print(f"wrote {out}")

    sample = X_te.head(5).to_dict(orient="records")
    (ARTIFACTS / "sample_request.json").write_text(
        json.dumps({"dataframe_records": sample}, indent=2, default=str), encoding="utf-8"
    )
    print(f"wrote {ARTIFACTS / 'sample_request.json'}")

    # --- exports/ : the course's hand-off convention, mirrored here ---------------
    # MLflow stays the source of truth; these are a portable copy for anyone who does
    # not have the tracking server. joblib, like cloudpickle, executes code on load.
    EXPORTS.mkdir(exist_ok=True)
    joblib.dump(pipe, EXPORTS / "bank_marketing_pipeline.joblib")
    (EXPORTS / "model_metadata.json").write_text(
        json.dumps(schema, indent=2), encoding="utf-8"
    )
    # allow_nan=False: pandas hands back float('nan') for the columns whose source value
    # was 'unknown', and json.dumps happily writes a bare NaN token, which is not JSON.
    # Strict parsers and HTTP clients reject the file, so the documented request example
    # could not actually be sent. null is what the contract declares for those fields.
    sample_json = [
        {k: (None if isinstance(v, float) and v != v else v) for k, v in row.items()}
        for row in sample
    ]
    (EXPORTS / "input_example.json").write_text(
        json.dumps(sample_json, indent=2, default=str, allow_nan=False), encoding="utf-8"
    )
    table.to_csv(EXPORTS / "experiment_comparison.csv", index=False)
    print(f"wrote {EXPORTS}/ (joblib pipeline, metadata, input example, comparison)")


if __name__ == "__main__":
    main()
