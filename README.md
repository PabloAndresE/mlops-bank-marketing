# Taller 1 MLOps — Reproducible pipeline + MLflow tracking

Supervised classification on the UCI **Bank Marketing** dataset: will a contacted client
subscribe to a term deposit? 28 tracked MLflow runs across a 2×2 design, a candidate
selected on validation only, scored once on a held-out split, and retrieved from the model
registry for inference without retraining.

**Author:** Pablo Andrés Encalada Andrade · MMIA 6024, USFQ

---

## Findings first

**1. A random train/test split on this dataset inflates performance by 1.8–2.4×.**

The file is chronologically ordered (verified: `month` runs in contiguous blocks may→dec
2008, 2009, 2010, and `nr.employed` decreases monotonically). The macroeconomic features
therefore encode the calendar. Under a random split the model learns "low euribor ⇒ yes"
from 2010 rows and applies it to other 2010 rows sitting in the test split — information
that does not exist when scoring a real prospect.

Compared at a constant feature regime, because a ratio taken across different feature sets
would be measuring two changes at once:

| feature regime | random split | temporal split | inflation |
|---|---|---|---|
| with macro features | 4.38× (ROC 0.809) | 1.85× (ROC 0.660) | **2.36×** |
| without macro features | 3.98× (ROC 0.784) | 2.18× (ROC 0.670) | **1.82×** |

Best validation lift over prevalence per cell. Both protocols are in the repo, logged as
separate runs with a `split_strategy` tag, so the gap is auditable rather than asserted.

**2. The macro indicators help when interpolating and hurt when extrapolating.**

Pre-registered as hypothesis P1 in [`DECISIONS.md`](DECISIONS.md) and committed before the
ablation ran. Removing the five macro columns changes validation lift by:

| model family | temporal split | random split |
|---|---|---|
| boosting (`hgb_lr0.03_deep`) | **+68%** (1.14× → 1.91×) | −10% (4.36× → 3.94×) |
| bagging (`rf_depth20`) | **+41%** (1.50× → 2.12×) | −9% (4.31× → 3.93×) |
| linear (`logreg_balanced_C1`) | +4% (1.85× → 1.93×) | −8% (4.12× → 3.81×) |

Same columns, same seed, opposite sign. The gain is ordered by model flexibility, which is
what makes the extrapolation mechanism credible instead of coincidental.

**3. The model does not transfer to the deployment period, and that is the real result.**

The selected candidate scores **2.18× on validation and 1.22× on held-out test**. The test
window is 2010, where the positive rate is 39.5% against 5.8% in training — a different
campaign regime, not merely a harder sample. At a 10% call budget the model captures 12.3%
of subscribers against 10% for calling at random.

This is reported as the headline rather than buried, because the alternative framing
("ROC-AUC 0.80") is available in this very repo under the random split and would be wrong.

---

## Problem and metric

Binary classification, target `y` (term deposit subscribed), **11.7% positive** after
deduplication.

**Primary metric: average precision (PR-AUC), reported as lift over prevalence.**

- Accuracy is disqualified: predicting "no" always scores 88.3%.
- The business decision is a ranking one — a fixed number of agent-hours, who gets called
  — so a threshold-free precision-recall summary is the right scalar.
- Prevalence differs ~7× between the temporal train (5.8%) and test (39.5%) splits, and
  PR-AUC is bounded below by prevalence. Raw AP would make the *harder* split look easier
  (test AP 0.482 > validation AP 0.244 while the model is genuinely worse). Every
  cross-split comparison uses `AP / prevalence`.
- ROC-AUC is logged alongside because it is prevalence-invariant; `recall_at_10pct` is the
  operational number; Brier score is logged because `class_weight="balanced"` models are
  expected to be badly calibrated and that should be visible, not hidden.

## Data

| | |
|---|---|
| Source | [UCI ML Repository, Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) (`bank-additional-full.csv`) |
| Citation | Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. DOI [10.24432/C5K306](https://doi.org/10.24432/C5K306) |
| Licence | CC BY 4.0 — redistribution permitted with attribution |
| SHA-256 | `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8` |
| Raw rows | 41,188 → **39,404** after deduplication (1,784 dropped) |
| Target | 11.67% positive |
| Splits | 70/15/15 → 27,582 / 5,911 / 5,911 |

The hash is verified by `make data`, logged as a tag on every run, and written into
`artifacts/serving_schema.json`. The dataset is gitignored; `make data` reconstructs it.

### Quality issues and what was done about each

| Issue | Finding | Treatment |
|---|---|---|
| Target leakage | `duration` is only known *after* the call ends | Dropped in `clean()`, before any split |
| Duplicates | 1,784 exact duplicates once `duration` is removed (only 12 with it present) | Deduplicated after the drop, before the split |
| Missing values | Encoded as the string `unknown`: `default` 20.9%, `education` 4.2%, `housing`/`loan` 2.4%, `job` 0.8%, `marital` 0.2% | → NaN, imputed **inside** the pipeline with `add_indicator=True` |
| Sentinel value | `pdays = 999` means "never contacted" (96.3% of rows) | Split into `was_contacted_before` (binary) + `pdays_since_contact` (NaN, imputed) |
| Irreducible noise | 237 feature-key groups carry discordant targets | Documented as a precision ceiling, not removed |
| Temporal drift | Positive rate 2.77% → 45.93% from first to last decile | Drove the split strategy (see below) |

### Splitting and leakage prevention

- **Temporal 70/15/15 by position is the primary protocol.** Cut points fixed before any
  model was trained. The drift inspection that motivated them used only the target and the
  calendar, never a model metric.
- **No transformation learns anything outside training.** Imputation, one-hot encoding and
  scaling all live inside the `sklearn.Pipeline`, so `fit` only ever sees the training
  split. `test_preprocessor_statistics_depend_only_on_fit_data` perturbs validation and
  asserts the learned medians do not move — it would fail if any statistic were computed
  over the full frame.
- **Near-duplicate leakage is bounded, not assumed**: 0.02% of validation rows and 0.00% of
  test rows share a feature key with training, asserted in the test suite.
- **Unseen category levels at scoring time** are handled by
  `OneHotEncoder(handle_unknown="infrequent_if_exist")` and covered by a test.

## Pipeline

```
ColumnTransformer
├── numeric     SimpleImputer(median, add_indicator) → StandardScaler (linear models only)
├── categorical SimpleImputer(most_frequent, add_indicator) → OneHotEncoder(min_frequency=20,
│                                                             handle_unknown=infrequent_if_exist)
└── binary      passthrough
                                      ↓
                     estimator (7 configurations, 4 families)
```

64–70 features out depending on the regime. Three algorithm families beyond the trivial
baseline: linear (`LogisticRegression` ×2), bagging (`RandomForest` ×2), boosting
(`HistGradientBoosting` ×2), plus `DummyClassifier` — because a model that cannot beat the
prior is noise and that should be in the table, not assumed away.

## MLflow tracking

Backend configurable via `MLFLOW_TRACKING_URI` (course convention), defaulting to
`sqlite:///mlruns.db` so the repo runs with no server up. Artifacts in `mlartifacts/`.

**32 runs**: 28 candidates (7 configurations × 2 split strategies × 2 feature regimes)
grouped under **4 parent sweep runs**, one per cell of the 2×2 design, so the experiment is
navigable in the UI instead of being 28 flat rows.

Logged per candidate run: run name, every estimator hyperparameter, seed, dataset SHA-256,
split strategy, feature regime, validation **and** training metrics (10 each),
`fit_seconds`, `predict_seconds`, `predict_ms_per_1k_rows`, `overfit_gap_ap`,
`n_features_out`, 15 custom tags (including `session_id` and `purpose` for one-query
filtering), four evaluation artifacts (PR curve, ROC curve, confusion matrix,
classification report), `schema.json`, the dataset metadata JSON, **native dataset
tracking** via `mlflow.log_input` for both the training and validation frames, and the
fitted pipeline with **model signature** and **input example**.

Verified via the API on the selected run: **35 metrics, 26 parameters, 15 custom tags**, a
signature with 15 input columns and a `(-1, 2)` float64 output, a stored input example, two
logged dataset inputs, and the artifact roots `dataset`, `evaluation`, `final_evaluation`,
`schema.json`.

Filtering a whole sweep, following the course's query convention:

```python
mlflow.search_runs(
    experiment_ids=[exp.experiment_id],
    filter_string="tags.session_id = '<id>' AND tags.purpose = 'candidate'",
    order_by=["metrics.val_ap_lift_over_prevalence DESC"],
)
```

### Accessing the tracking data without running anything

`mlflow_tracking.db` (2.1 MB) is **committed**: all 63 runs across both experiments, 1078
metrics and 748 parameters, with artifact paths rewritten repository-relative so it opens
from a fresh clone.

```bash
make ui-committed   # mlflow ui --backend-store-uri sqlite:///mlflow_tracking.db
```

Metrics, parameters, tags, the run hierarchy and the dataset inputs are all browsable
immediately. The binary artifacts (fitted pipelines and per-run figures) are **not**
committed — they total 1.5 GB — so artifact links in that view will be empty. The figures
that the report actually relies on are committed separately under
`artifacts/final_evaluation/`, and `make train && make seeds` regenerates everything else.

```bash
make ui       # the live local database, after running make train
make bundle   # regenerate the portable mlflow_tracking.db
```

UI evidence in [`reports/`](reports/):

| | |
|---|---|
| `mlflow_ui_runs.png` | "32 matching runs", the four parent sweeps collapsed over their candidates |
| `mlflow_run_selected.png` | the selected run: 35 metrics, 26 params, `Parent run: sweep__temporal__nomacro`, the logged dataset `bank-marketing-train-temporal-nomacro (74adfc578bf77a7f)`, all tags, and `bank-marketing-propensity v1` |

![MLflow run table](reports/mlflow_ui_runs.png)
![Selected run](reports/mlflow_run_selected.png)

## Comparison and selection

Full table: [`artifacts/comparison_all_runs.csv`](artifacts/comparison_all_runs.csv).
Selection pool fixed in advance: `split=temporal, regime=nomacro`, excluding the baseline,
ranked by validation AP lift. **Test was not consulted.**

| run | lift | ROC-AUC | recall@10% | overfit gap | fit (s) |
|---|---|---|---|---|---|
| **`rf_depth10__temporal__nomacro`** | **2.183** | 0.670 | 0.284 | −0.028 | 1.5 |
| `rf_depth20__temporal__nomacro` | 2.116 | 0.666 | 0.260 | **+0.288** | 1.7 |
| `logreg_balanced_C0.05__temporal__nomacro` | 1.956 | 0.667 | 0.258 | −0.053 | 0.4 |
| `hgb_lr0.1__temporal__nomacro` | 1.942 | 0.654 | 0.234 | +0.047 | 0.9 |
| `logreg_balanced_C1__temporal__nomacro` | 1.934 | 0.666 | 0.254 | −0.043 | 0.4 |
| `hgb_lr0.03_deep__temporal__nomacro` | 1.915 | 0.641 | 0.261 | +0.054 | 2.8 |
| `dummy_prior__temporal__nomacro` | 1.000 | 0.500 | 0.086 | — | 0.3 |

**Justification for `rf_depth10`:**

- *Performance* — highest lift and highest recall@10% (0.284), the operational metric.
  **Replicated over 5 seeds** (see below): 2.1845 ± 0.0160 against `rf_depth20`'s
  2.0985 ± 0.0128. The per-seed ranges do not overlap — `rf_depth10`'s worst seed beats
  `rf_depth20`'s best — so the ordering is a real effect, not a single-seed accident.
- *Complexity* — `rf_depth20` carries a **+0.2845 ± 0.0025** train-validation gap against
  `rf_depth10`'s **−0.0279 ± 0.0016**. It is memorising the training period, and under
  confirmed drift that is the failure mode to avoid. The gap's tiny standard deviation
  says this is structural to the configuration, not a seed artifact.
- *Cost* — 1.5 s to fit, ~0.05 s to score 5,911 rows. The deep boosting model costs 2× the
  fit time to score *worse*. The logistic models are 4× cheaper and within 12%, so if
  interpretability were a hard requirement the honest answer is that `logreg_balanced_C0.05`
  is a defensible choice too; it was not selected only because the declared rule was
  maximum lift.

### Seed replication (pre-registered as P2, hypothesis refuted)

6 configurations × seeds 42–46, same split, same features. Logged to a separate experiment
so replicates cannot contaminate the comparison table above. Full table and reasoning in
[`DECISIONS.md`](DECISIONS.md); raw data in `artifacts/seed_sweep_summary.csv`.

| configuration | lift mean ± std | range |
|---|---|---|
| `rf_depth10` | **2.1845 ± 0.0160** | 2.1708 – 2.2105 |
| `rf_depth20` | 2.0985 ± 0.0128 | 2.0855 – 2.1158 |
| `hgb_lr0.03_deep` | 1.9818 ± 0.0595 | 1.9149 – 2.0670 |
| `hgb_lr0.1` | 1.9709 ± 0.0446 | 1.9289 – 2.0429 |
| `logreg_balanced_C0.05` | 1.9557 ± 0.0000 | — |
| `logreg_balanced_C1` | 1.9339 ± 0.0000 | — |

The pre-registered hypothesis was that the top-2 ranges would overlap. **They do not**: the
means are 5.93 pooled standard deviations apart. An earlier version of this README asserted
the ordering was "within plausible seed noise"; that was never measured and it was wrong.

Two things the sweep exposes that a single run hides: the logistic models have *exactly*
zero variance (`lbfgs` on a fixed design matrix is deterministic, `random_state` is never
used), and boosting is 3–4× noisier than the forests because `early_stopping` carves its
internal validation slice by seed. No single boosting run should be read as a precise number.

Scope: the temporal split is deterministic, so this measures **training variance only**.
Sampling variance of the data would need a rolling-origin or bootstrap scheme.

### Held-out test (scored once, model not refitted)

| metric | validation | **test** |
|---|---|---|
| prevalence | 0.112 | 0.395 |
| AP lift over prevalence | 2.183 | **1.220** |
| ROC-AUC | 0.670 | **0.613** |
| recall @ 10% budget | 0.284 | **0.123** |
| F1 @ 0.5 | — | 0.553 |
| Brier | — | 0.250 |

Confusion matrix at threshold 0.5: 1,761 TN / 1,816 FP / 748 FN / 1,586 TP. The model
predicts "yes" for 58% of the test set because it was fitted where the base rate was 5.8%
and scored where it is 39.5%. The threshold is not transferable across regimes; the
ranking is what survives, and it survives weakly.

## Retrieval and inference

```bash
make predict
```

Loads `models:/bank-marketing-propensity@champion` from the registry and scores records
with no access to the training code:

```
loading models:/bank-marketing-propensity@champion
  source run : rf_depth10__temporal__nomacro
  dataset sha: 74adfc578bf77a7f...
  test lift  : 1.220x
scored 5 records without retraining:
    score decision
0  0.4774     skip
2  0.5063     call
```

`artifacts/serving_schema.json` is the contract for the week-2 FastAPI service: model URI,
source run, dataset hash, feature lists by type, dtypes, categorical levels, and the
validation/test metrics the service should report. `src/predict.py` validates incoming
records against it and **raises on a missing column** rather than letting it become a
silently imputed median.

## Relation to the course notebooks (04 / 05)

Conventions from the lab notebooks adopted here: `MLFLOW_TRACKING_URI` from the
environment, `session_id` + `purpose` tags, nested runs under a parent sweep,
`mlflow.log_input` with `mlflow.data.from_pandas`, `log_dict` for `schema.json`,
`serialization_format="cloudpickle"`, and an `exports/` folder with the joblib pipeline,
`model_metadata.json`, `input_example.json` and `experiment_comparison.csv`.

`cloudpickle` is used for the same reason notebook 05 gives — it avoids skops' trusted-type
lists differing across algorithms and versions. Notebook 04's skops route fails on this
pipeline for a concrete reason worth noting: a `ColumnTransformer` with `add_indicator=True`
requires `numpy.dtype` *and* `sklearn.tree._tree.Tree` for the forests, and the list grows
with every estimator added. Both notebooks are right that these formats execute code on
load, so only artifacts produced by this repo should be loaded.

Three deliberate departures, with reasons:

| | Notebooks | Here | Why |
|---|---|---|---|
| Split | 60/20/20 stratified random | 70/15/15 temporal | The assignment allows a justified equivalent. On synthetic i.i.d. churn a random split is correct; on this dataset it leaks the calendar (measured: 1.8–2.4× inflation). |
| Ranking metric | `val_f1` from `predict()` at threshold 0.5 | `val_ap_lift_over_prevalence` from `predict_proba` | F1 at a fixed threshold is workable at the notebooks' 21.2% prevalence (verified by re-running their generator at `SEED=42`), where 0.5 sits near a sensible operating point. Here prevalence is 11.7% overall, 5.8% in temporal training and 39.5% in test, so F1 would mostly measure where the threshold landed rather than ranking quality. `val_f1` is still logged on every run, so the notebooks' ordering is reproducible from these runs. |
| Baseline | none | `DummyClassifier(strategy="prior")` in every sweep | Without it there is no way to tell 1.14× lift (`hgb_lr0.03_deep` temporal) from a working model. That run is barely above the prior and would have read as a legitimate result. |

## Reproducing

```bash
make setup     # venv + pinned dependencies
make data      # download from UCI, verify SHA-256
make test      # 11 tests, including the leakage assertions
make train     # 28 MLflow runs (~1 min)
make seeds     # 5-seed replication of the selection pool
make select    # comparison, selection, test evaluation, registry, exports/
make predict   # load from registry, score without retraining
```

To log against a shared tracking server instead of local sqlite:

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
```

Deterministic given `seed=42` and the pinned versions in `requirements.txt`. The sklearn
pin matters: estimator defaults change between minor versions and the numbers above stop
reproducing.

## Limitations

- **Variance is measured for the selection pool only.** The 5-seed sweep covers the 6
  candidates under `temporal`/`nomacro`. The other three cells of the 2×2 design are
  single-seed, so the ablation deltas in finding 2 (+28% to +68%) carry no error bars.
  They are far larger than the training variance measured here (0.013–0.060×), but that is
  an argument by extrapolation, not a measurement.
- **Training variance only.** The temporal split is deterministic, so the sweep says
  nothing about how much the result would move on a different sample of customers. A
  rolling-origin scheme over the campaign periods is the honest next step.
- **No hyperparameter search.** Seven hand-chosen configurations covering four families.
  A proper search would need nested validation to avoid selection bias, which was out of
  scope here.
- **The test split is a different regime, not a harder sample.** It measures transfer
  across a structural break in the campaign. It is the right question for deployment and
  the wrong one for comparing against published numbers on this dataset, which use random
  splits.
- **Scores are not calibrated.** `class_weight="balanced"` distorts probabilities by
  design (Brier 0.250). Usable as a ranking, not as a probability of subscription.
- **No cross-validation on the temporal split.** A rolling-origin scheme would give a
  variance estimate across periods and is the obvious next step.
- **Published comparisons omitted on purpose.** Literature numbers on this dataset come
  from different splits and often include `duration`; putting them in a table beside these
  would be a protocol mismatch.

## Repository layout

```
src/data.py       loading, hashing, cleaning, feature regimes, splitting
src/pipeline.py   ColumnTransformer + model zoo
src/metrics.py    metrics and evaluation artifacts
src/train.py      MLflow run loop (--split, --drop-macro)
src/select.py     API comparison, selection, test evaluation, registry, schema export
src/predict.py    registry retrieval + inference, no training
src/seed_sweep.py seed replication of the selection pool
tests/            11 tests, leakage assertions included
DECISIONS.md      decision log + pre-registration P1 and its result
artifacts/        comparison table, serving schema, evaluation figures
exports/          portable hand-off: joblib pipeline, metadata, input example
reports/          MLflow UI evidence
```
