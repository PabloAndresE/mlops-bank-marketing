"""Data loading, integrity hashing and splitting for the Bank Marketing dataset.

Source: Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C5K306  (CC BY 4.0)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

RAW_CSV = Path("data/raw/unzipped/ba/bank-additional/bank-additional-full.csv")

TARGET = "y"

# `duration` is excluded on purpose. The dataset's own documentation states it is only
# known AFTER the call ends, so it is unavailable at scoring time: including it is target
# leakage, not feature engineering.
LEAKY_COLUMNS = ["duration"]

# 999 is a sentinel for "never contacted before", not a real number of days. Left as-is it
# would dominate any distance- or split-based model.
PDAYS_SENTINEL = 999

# These string literals mean "missing", not a category level, in the source file.
MISSING_TOKEN = "unknown"

CATEGORICAL = [
    "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "poutcome",
]
# Macroeconomic indicators. They are the strongest predictors under a random split and
# also the ones that encode the calendar, so under a temporal split the model must
# extrapolate outside the range it was fitted on. The `--drop-macro` ablation measures
# exactly that trade-off.
MACRO = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]

NUMERIC_BASE = ["age", "campaign", "previous", "pdays_since_contact"]
NUMERIC = NUMERIC_BASE + MACRO
BINARY = ["was_contacted_before"]

FEATURES = CATEGORICAL + NUMERIC + BINARY


def feature_sets(drop_macro: bool = False) -> tuple[list[str], list[str], list[str]]:
    """Return (categorical, numeric, binary) for the requested feature regime."""
    numeric = NUMERIC_BASE if drop_macro else NUMERIC
    return list(CATEGORICAL), list(numeric), list(BINARY)


def feature_names(drop_macro: bool = False) -> list[str]:
    cat, num, binr = feature_sets(drop_macro)
    return cat + num + binr


@dataclass(frozen=True)
class DatasetMeta:
    """Everything needed to prove which bytes produced a given run."""

    source_url: str
    license: str
    sha256: str
    n_rows_raw: int
    n_rows_after_dedup: int
    n_duplicates_dropped: int
    positive_rate: float
    split_strategy: str
    n_train: int
    n_val: int
    n_test: int
    train_positive_rate: float
    val_positive_rate: float
    test_positive_rate: float

    def to_json(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


def file_sha256(path: Path = RAW_CSV) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_raw(path: Path = RAW_CSV) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `make data` (see README) to download it from UCI."
        )
    return pd.read_csv(path, sep=";")


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop leakage, decode sentinels and missing tokens. No fitting happens here.

    Every operation is row-local (depends only on the row it touches), so applying it
    before the split cannot leak information between splits. Anything that learns a
    statistic from the data lives in the sklearn Pipeline instead.
    """
    df = df.copy()

    # Order matters. `duration` is dropped FIRST, then rows are deduplicated: two records
    # identical in every feature and in the target but differing only in call length are
    # the same observation for a model that cannot see call length. Deduplicating before
    # the drop hides them — measured: 12 duplicates with `duration` present, 1784 without.
    df = df.drop(columns=LEAKY_COLUMNS)

    # Dedup before splitting so an identical observation cannot land on both sides.
    # `keep="first"` preserves the chronological order of the survivors.
    n_before = len(df)
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    n_dropped = n_before - len(df)

    df["was_contacted_before"] = (df["pdays"] != PDAYS_SENTINEL).astype(int)
    df["pdays_since_contact"] = df["pdays"].replace(PDAYS_SENTINEL, np.nan)
    df = df.drop(columns=["pdays"])

    for col in CATEGORICAL:
        df[col] = df[col].replace(MISSING_TOKEN, np.nan)

    df[TARGET] = (df[TARGET] == "yes").astype(int)
    return df, n_dropped


# 60/20/20, the proportions used in the course notebooks. The earlier 70/15/15 is kept
# reachable through `ratios` so the pre-registered temporal analysis still reproduces.
COURSE_RATIOS = (0.60, 0.20, 0.20)


def split(
    df: pd.DataFrame,
    strategy: str = "random",
    seed: int = 42,
    ratios: tuple[float, float, float] = COURSE_RATIOS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into train/validation/test.

    `random`: stratified shuffle, the protocol taught in the course. This is the default
    and the one the selected model is chosen under.

    `temporal`: cut by position. The source file is ordered chronologically (verified:
    month blocks run may->dec 2008, then 2009, then 2010, and nr.employed decreases
    monotonically), so this reproduces the deployment regime of training on the past and
    scoring the future. Retained as the measured contrast, not as the selection protocol.
    """
    train_frac, val_frac, _ = ratios
    n = len(df)
    i_train, i_val = int(train_frac * n), int((train_frac + val_frac) * n)

    if strategy == "temporal":
        return (
            df.iloc[:i_train].copy(),
            df.iloc[i_train:i_val].copy(),
            df.iloc[i_val:].copy(),
        )
    if strategy == "random":
        from sklearn.model_selection import train_test_split

        train, rest = train_test_split(
            df, train_size=train_frac, random_state=seed, stratify=df[TARGET]
        )
        # val_frac and test_frac are shares of the whole, so rescale against what is left.
        val_share = val_frac / (1.0 - train_frac)
        val, test = train_test_split(
            rest, train_size=val_share, random_state=seed, stratify=rest[TARGET]
        )
        return train.copy(), val.copy(), test.copy()
    raise ValueError(f"unknown split strategy: {strategy!r}")


def build(strategy: str = "random", seed: int = 42):
    """Return (train, val, test, meta) ready for the pipeline."""
    raw = load_raw()
    df, n_dropped = clean(raw)
    train, val, test = split(df, strategy=strategy, seed=seed)

    meta = DatasetMeta(
        source_url="https://archive.ics.uci.edu/static/public/222/bank+marketing.zip",
        license="CC BY 4.0 (Moro, Rita & Cortez, 2014)",
        sha256=file_sha256(),
        n_rows_raw=len(raw),
        n_rows_after_dedup=len(df),
        n_duplicates_dropped=n_dropped,
        positive_rate=float(df[TARGET].mean()),
        split_strategy=strategy,
        n_train=len(train),
        n_val=len(val),
        n_test=len(test),
        train_positive_rate=float(train[TARGET].mean()),
        val_positive_rate=float(val[TARGET].mean()),
        test_positive_rate=float(test[TARGET].mean()),
    )
    return train, val, test, meta


def xy(df: pd.DataFrame, drop_macro: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    return df[feature_names(drop_macro)], df[TARGET]
