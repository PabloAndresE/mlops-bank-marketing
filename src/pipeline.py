"""Preprocessing pipeline and model zoo.

Every transformation that learns a statistic (medians, category levels, scaling) lives
inside the Pipeline, so `fit` only ever sees the training split. This is what prevents
preprocessing leakage; doing the same work with pandas before the split would silently
leak validation and test statistics into training.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import feature_sets


def build_preprocessor(scale: bool = True, drop_macro: bool = False) -> ColumnTransformer:
    """Impute -> encode -> (optionally) scale.

    `add_indicator=True` on both branches keeps the fact that a value was missing as its
    own feature. That matters here: `default` is 'unknown' for 21% of rows, and
    not-answering is plausibly informative rather than random.
    """
    categorical_cols, numeric_cols, binary_cols = feature_sets(drop_macro)

    numeric_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))

    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent", add_indicator=True)),
            # handle_unknown="infrequent_if_exist" keeps scoring alive when a category
            # level appears in production that training never saw.
            (
                "encode",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=20,
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps), numeric_cols),
            ("cat", categorical, categorical_cols),
            ("bin", "passthrough", binary_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def model_zoo(seed: int = 42) -> dict[str, dict]:
    """Candidate configurations. Keys become MLflow run names."""
    return {
        "dummy_prior": {
            "estimator": DummyClassifier(strategy="prior"),
            "scale": False,
            "family": "baseline",
            "notes": "Trivial baseline. Any model that does not beat it is noise.",
        },
        "logreg_balanced_C1": {
            "estimator": LogisticRegression(
                C=1.0, max_iter=2000, class_weight="balanced", random_state=seed
            ),
            "scale": True,
            "family": "linear",
            "notes": "Interpretable reference; coefficients are auditable by the business.",
        },
        "logreg_balanced_C0.05": {
            "estimator": LogisticRegression(
                C=0.05, max_iter=2000, class_weight="balanced", random_state=seed
            ),
            "scale": True,
            "family": "linear",
            "notes": "Stronger L2. Tests whether the linear fit is variance-limited.",
        },
        "rf_depth10": {
            "estimator": RandomForestClassifier(
                n_estimators=400, max_depth=10, min_samples_leaf=20,
                class_weight="balanced_subsample", n_jobs=-1, random_state=seed,
            ),
            "scale": False,
            "family": "bagging",
            "notes": "Depth-capped to keep inference cheap and limit overfit.",
        },
        "rf_depth20": {
            "estimator": RandomForestClassifier(
                n_estimators=400, max_depth=20, min_samples_leaf=5,
                class_weight="balanced_subsample", n_jobs=-1, random_state=seed,
            ),
            "scale": False,
            "family": "bagging",
            "notes": "Higher capacity; the complexity/benefit question for selection.",
        },
        "hgb_lr0.1": {
            "estimator": HistGradientBoostingClassifier(
                learning_rate=0.1, max_iter=300, max_leaf_nodes=31,
                early_stopping=True, validation_fraction=0.15, random_state=seed,
            ),
            "scale": False,
            "family": "boosting",
            "notes": "Usual strong default on tabular data.",
        },
        "hgb_lr0.03_deep": {
            "estimator": HistGradientBoostingClassifier(
                learning_rate=0.03, max_iter=600, max_leaf_nodes=63, min_samples_leaf=40,
                l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
                random_state=seed,
            ),
            "scale": False,
            "family": "boosting",
            "notes": "Slower schedule, more capacity, explicit L2.",
        },
    }


def build_pipeline(estimator, scale: bool = True, drop_macro: bool = False) -> Pipeline:
    return Pipeline(
        [("prep", build_preprocessor(scale=scale, drop_macro=drop_macro)), ("clf", estimator)]
    )
