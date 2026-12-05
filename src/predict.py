"""Load the registered model from MLflow and score new records. No training happens here.

This is the retrieval path the week-2 FastAPI service will reuse: the process knows only
the model URI and the exported schema, never the training code.

Usage:
    python -m src.predict                          # scores a built-in sample
    python -m src.predict --input my_records.json  # {"dataframe_records": [...]}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlflow
import pandas as pd

from .train import ARTIFACTS, TRACKING_URI

MODEL_URI = "models:/bank-marketing-propensity@champion"
SCHEMA_PATH = ARTIFACTS / "serving_schema.json"


def load_schema() -> dict:
    if not SCHEMA_PATH.exists():
        raise FileNotFoundError(f"{SCHEMA_PATH} missing — run `python -m src.select`")
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def coerce(records: list[dict], schema: dict) -> pd.DataFrame:
    """Align incoming records to the training schema.

    Validating here rather than inside the model keeps the failure mode loud: a missing
    column raises instead of silently becoming NaN and scoring as an imputed median.
    """
    expected = (
        schema["input_features"]["categorical"]
        + schema["input_features"]["numeric"]
        + schema["input_features"]["binary"]
    )
    df = pd.DataFrame.from_records(records)
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    extra = [c for c in df.columns if c not in expected]
    if extra:
        print(f"  note: ignoring unexpected columns {extra}")
    df = df[expected]
    for col, dtype in schema["dtypes"].items():
        if col in df.columns and dtype.startswith(("int", "float")):
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=ARTIFACTS / "sample_request.json")
    ap.add_argument("--model-uri", default=MODEL_URI)
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    mlflow.set_tracking_uri(TRACKING_URI)
    schema = load_schema()

    print(f"loading {args.model_uri}")
    try:
        model = mlflow.sklearn.load_model(args.model_uri)
    except Exception as exc:
        # A fresh clone has the committed tracking database but no local registry, so
        # this is the first thing a reviewer hits. Say what to run instead of raising a
        # SQLAlchemy traceback at them.
        raise SystemExit(
            f"Could not load {args.model_uri}.\n"
            "The model registry is created locally by the training pipeline. Run:\n"
            "    make train && make select\n"
            "Alternatively, score with the exported pipeline, which needs no registry:\n"
            "    python -c \"import joblib,json,pandas as pd; \\\n"
            "        p=joblib.load('exports/bank_marketing_pipeline.joblib'); \\\n"
            "        print(p.predict_proba(pd.DataFrame("
            "json.load(open('exports/input_example.json'))))[:,1])\"\n"
            f"\nUnderlying error: {type(exc).__name__}: {exc}"
        ) from exc
    print(f"  source run : {schema['source_run_name']}")
    print(f"  dataset sha: {schema['dataset_sha256'][:16]}...")
    print(f"  test lift  : {schema['test_metrics']['ap_lift_over_prevalence']:.3f}x")

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    records = payload["dataframe_records"] if isinstance(payload, dict) else payload
    X = coerce(records, schema)

    proba = model.predict_proba(X)[:, 1]
    out = pd.DataFrame(
        {
            "score": proba.round(4),
            "decision": ["call" if p >= args.threshold else "skip" for p in proba],
        }
    )
    print(f"\nscored {len(out)} records without retraining:")
    print(out.to_string(index=True))

    dest = ARTIFACTS / "predictions.csv"
    out.to_csv(dest, index=False)
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
