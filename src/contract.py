"""Derive the API input contract from the dataset domain, not from one split.

Why this exists: `artifacts/serving_schema.json` built `categorical_levels` from the test
split, which is wrong for a serving contract. The test split happens to contain only
`default="no"`, so a schema built from it would reject `default="yes"` — a legitimate
value the model was trained on. Conversely the training split has no `month="sep"`
(the temporal cut ends before it), so a contract built from training alone would reject
a month that genuinely occurs.

The contract therefore comes from the full source dataset: the real domain of each
variable. Values the encoder never saw are still accepted and handled by
`handle_unknown="infrequent_if_exist"`; the contract's job is to reject typos and
garbage, not to re-implement the encoder.

Usage:
    python -m src.contract
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib

from . import data as D
from .select import SELECTION_REGIME
from .train import EXPORTS

OUT_PATH = Path("service/contract.json")
ARTIFACT = EXPORTS / "bank_marketing_pipeline.joblib"


def build() -> dict:
    raw = D.load_raw()
    df, _ = D.clean(raw)
    # The selected model uses the "full" regime, so the macro indicators are part of the
    # request contract. Their source names contain dots, which are not valid Python
    # identifiers -- the API exposes them under those exact names via Pydantic aliases.
    cat_cols, num_cols, bin_cols = D.feature_sets(drop_macro=False)

    # Levels the fitted encoder actually knows, for documentation. Anything outside this
    # set is accepted by the API and routed to the encoder's infrequent bucket.
    encoder_levels: dict[str, list[str]] = {}
    if ARTIFACT.exists():
        pipe = joblib.load(ARTIFACT)
        enc = pipe.named_steps["prep"].named_transformers_["cat"].named_steps["encode"]
        cols = pipe.named_steps["prep"].transformers_[1][2]
        encoder_levels = {
            c: sorted(str(x) for x in cats) for c, cats in zip(cols, enc.categories_)
        }

    categorical = {}
    for col in cat_cols:
        observed = sorted(str(x) for x in df[col].dropna().unique())
        known = encoder_levels.get(col, [])
        categorical[col] = {
            "allowed": observed,
            "nullable": bool(df[col].isna().any()),
            "null_means": "the source encodes missing as the string 'unknown'",
            "seen_in_training": known,
            "accepted_but_unseen": sorted(set(observed) - set(known)),
        }

    numeric = {}
    for col in num_cols:
        s = df[col].dropna()
        numeric[col] = {
            "dtype": "integer" if col in ("age", "campaign", "previous") else "number",
            "observed_min": float(s.min()),
            "observed_max": float(s.max()),
            "nullable": bool(df[col].isna().any()),
            "python_name": col.replace(".", "_"),
        }

    return {
        "schema_version": "1.0",
        "derived_from": "full source dataset (not a single split)",
        "feature_regime": SELECTION_REGIME,
        "dataset_sha256": D.file_sha256(),
        "n_features": len(cat_cols) + len(num_cols) + len(bin_cols),
        "feature_order": cat_cols + num_cols + bin_cols,
        "categorical": categorical,
        "numeric": numeric,
        "binary": {
            col: {"allowed": [0, 1]} for col in bin_cols
        },
        "cross_field_rules": [
            {
                "rule": "was_contacted_before == 0 implies pdays_since_contact is null",
                "reason": (
                    "pdays=999 in the source is a sentinel for 'never contacted'. The two "
                    "fields are a decoded pair; an un-contacted client cannot have days "
                    "since contact."
                ),
            }
        ],
        "output": {
            "probability": "P(subscribes) in [0, 1]",
            "calibration": "rank-calibrated only; class_weight='balanced' distorts levels",
        },
    }


def main() -> None:
    contract = build()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(contract, indent=2), encoding="utf-8")
    print(f"wrote {OUT_PATH}")
    print(f"  {contract['n_features']} features")
    for col, spec in contract["categorical"].items():
        extra = spec["accepted_but_unseen"]
        note = f"  (accepted but unseen in training: {extra})" if extra else ""
        print(f"  {col}: {len(spec['allowed'])} levels{note}")


if __name__ == "__main__":
    main()
