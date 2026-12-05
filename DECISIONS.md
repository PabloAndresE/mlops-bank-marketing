# Decision log

Chronological record of design decisions and pre-registered experiments. Each
pre-registration is committed **before** the run that tests it, so the order is
verifiable in `git log` rather than asserted here.

---

## D1 — Dataset choice: UCI Bank Marketing (`bank-additional-full.csv`)

Picked over the usual tabular defaults for three reasons that map onto the rubric:

1. It carries a **documented target leak** (`duration`), so leakage prevention is a
   measurable decision rather than a paragraph.
2. It is **imbalanced** (11.3% positive), which forces the primary metric to be justified
   instead of defaulting to accuracy.
3. It has **real missing values** encoded as the string `unknown` (up to 20.9% of
   `default`), which gives imputation something to do.

Licence CC BY 4.0, direct download, no authentication.

## D2 — `duration` is dropped

The source documentation states `duration` is only known after the call ends and that
"this attribute highly affects the output target... should be discarded if the intention
is to have a realistic predictive model". Keeping it produces ROC-AUC around 0.93 that
cannot be reproduced at scoring time. It is removed in `clean()`, before any split.

## D3 — Deduplicate before splitting

12 exactly-duplicated rows. Removed with `keep="first"` so chronological order survives.
Dropping them after the split would allow an identical row to appear in both train and
test, which is leakage of the cheapest kind.

## D4 — Split strategy: temporal is primary, random is the contrast

Verified empirically (not assumed) that the source file is in chronological order: the
`month` column runs may→dec 2008, then mar→dec 2009, then mar→nov 2010 in contiguous
blocks, and `nr.employed` decreases monotonically across those blocks.

The target rate moves from **2.77% in the first decile to 45.93% in the last**, while
`euribor3m` falls from 4.86 to 0.80. The macro features therefore encode the calendar.
Under a random split the model can learn "low euribor ⇒ yes" from 2010 rows and apply it
to other 2010 rows sitting in the test split — information that does not exist at
deployment time.

Decision: 70/15/15 **by position** is the primary protocol. The stratified random split
is run as a second experiment purely to quantify how much optimism it buys.

Cut points were fixed at 70/15/15 before any model was trained. The drift inspection above
is split *design* evidence, not result selection — no model metric was consulted to choose
the cuts.

## D5 — Primary metric: average precision (PR-AUC), reported as lift over prevalence

A constant "no" predictor scores 88.7% accuracy, so accuracy is disqualified. The business
decision is a ranking problem under a fixed call budget, which makes a threshold-free
precision-recall summary the right scalar.

Prevalence differs by a factor of ~7 between the temporal train (5.6%) and temporal test
(38.4%) splits, and PR-AUC is bounded below by prevalence. Raw AP is therefore **not
comparable across these splits**, and the harder split would look easier. Every comparison
uses `ap_lift_over_prevalence = AP / prevalence`; ROC-AUC is reported alongside because it
is prevalence-invariant. `recall_at_10pct` is the operational metric: of all eventual
subscribers, how many are in the top 10% of the call list.

## D6 — `pdays = 999` is a sentinel, not a duration

96.3% of rows. Split into `was_contacted_before` (binary) and `pdays_since_contact`
(NaN when never contacted, median-imputed inside the pipeline with a missingness
indicator). Left as 999 it is an outlier that dominates any scaled or split-based model.

## D7 — `unknown` becomes NaN with an explicit missingness indicator

`default` is `unknown` for 20.9% of rows. Not-answering a question about credit default is
plausibly informative, so discarding that signal by plain imputation would be a loss.
`SimpleImputer(add_indicator=True)` imputes *and* keeps a binary column recording that the
value was missing, which gets both behaviours without hand-written feature code.

---

## PRE-REGISTRATION P1 — macro features under covariate shift

*Committed before the ablation was run.*

**Observation that motivates it.** Under the temporal split every model does badly
(best val lift 1.91×, ROC-AUC 0.634) while under the random split the same configurations
reach 4.21× and 0.805. Additionally the most flexible family (HistGradientBoosting) is the
**worst** temporally (1.35–1.48×) and competitive randomly (4.13–4.18×).

**Hypothesis.** The five macroeconomic indicators (`emp.var.rate`, `cons.price.idx`,
`cons.conf.idx`, `euribor3m`, `nr.employed`) are the dominant cause. They are near-constant
within the training period and move outside its observed range afterwards, so a model that
leans on them must extrapolate. Flexible models lean on them harder, which explains the
inversion of the model ranking between the two splits.

**Procedure.** Re-run all 7 configurations under both splits with the macro block removed
(`--drop-macro`), giving a 2×2 design (split × feature regime), 28 runs total, same seed,
same cut points, no other change.

**Decision criterion, fixed in advance.**

- H1 is **supported** if dropping the macro block *improves* temporal validation lift for
  the boosting family, and the temporal model ranking moves toward the random-split
  ranking.
- H1 is **refuted** if temporal lift does not improve, or degrades, for the boosting
  family.

Either outcome is reported. If refuted, the macro features are not the explanation and the
collapse is attributed to genuine concept drift in the campaign itself.
---

## D8 — Deduplicate AFTER dropping `duration` (correction)

Found by a failing test, not by inspection. The original `clean()` deduplicated the full
row *before* dropping `duration`, which found only **12** duplicates. Dropping `duration`
first finds **1784**: those rows are identical in every feature and in the target, and
differ only in call length — a column this model cannot see. They are one observation.

Impact under the temporal split turned out to be small (0.02% of validation rows share a
feature key with training, 0.00% of test, because `month` separates the periods), but the
fix matters for the random split, where ~2k duplicate observations would be scattered
across both sides at random. Bounded by `test_feature_collision_rate_is_negligible`.

Note that 237 feature-key groups carry **discordant targets**. Those are not leakage: they
are customers indistinguishable under the available features who answered differently, and
they set a hard ceiling on achievable precision.

---
