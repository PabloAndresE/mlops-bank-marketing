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

## RESULT P1 — supported on the primary criterion, partially on the secondary

Run after the pre-registration above was committed (`git log` shows the order). All numbers
are validation lift over prevalence, 28 runs.

**Primary criterion — boosting improves temporally without the macro block: SUPPORTED.**

| configuration | temporal + macro | temporal − macro | change |
|---|---|---|---|
| `hgb_lr0.03_deep` | 1.14× | **1.91×** | +68% |
| `hgb_lr0.1` | 1.54× | **1.94×** | +26% |
| `rf_depth20` | 1.50× | **2.12×** | +41% |
| `rf_depth10` | 1.70× | **2.18×** | +28% |
| `logreg_balanced_C1` | 1.85× | 1.93× | +4% |

`hgb_lr0.03_deep` with macro features scores 1.14× — barely above the trivial baseline,
despite being the strongest family under a random split. The ordering by how much each
family gains is itself the evidence: the more flexible the model, the more the macro block
was hurting it, exactly as predicted.

The mirror image holds, which is the part that makes the mechanism credible rather than
coincidental. Under the random split, removing the same columns **costs** performance:

| configuration | random + macro | random − macro | change |
|---|---|---|---|
| `hgb_lr0.1` | 4.38× | 3.98× | −9% |
| `rf_depth20` | 4.31× | 3.93× | −9% |
| `logreg_balanced_C1` | 4.12× | 3.81× | −8% |

Same columns, same models, same seed: **+28 to +68% when extrapolating, −8 to −9% when
interpolating.** The macro indicators are a predictor borrowed from the future.

**Secondary criterion — temporal ranking moves toward the random ranking: PARTIAL.**

Stated honestly because it was in the criterion. Removing the macro block does move the
temporal ranking: tree ensembles go from losing to logistic regression (temporal+macro:
logreg 1.85× > rf 1.70×) to beating it (temporal−macro: rf 2.18× > logreg 1.93×), which is
the random-split ordering. But the alignment is incomplete — boosting is the top family
under both random regimes and still sits below random forest temporally. So the macro
block explains most of the inversion, not all of it, and some genuine drift in how the
campaign itself behaved remains unaccounted for.

**What does not change.** Removing the macro block does not rescue the model. The best
temporal validation lift is 2.18× against 4.38× for the random split, and the held-out test
score is worse still. The macro features were making a bad situation worse; they were not
the cause of it.

---

## PRE-REGISTRATION P2 — is the candidate ranking real or seed noise?

*Committed before the sweep was run.*

**Observation that motivates it.** Selection ranked `rf_depth10` (2.183×) above
`rf_depth20` (2.116×) on a single seed. The difference is 0.067×, roughly 3% relative. The
README already warns that differences below ~0.1× should not be read as real, but that
threshold was asserted, never measured.

**Hypothesis.** The top-2 ordering is not separable from training variance at 5 seeds.

**Procedure.** Re-run the 6 non-baseline configurations under `temporal`/`nomacro` with
seeds 42–46, same split, same features, nothing else changed. Logged to a separate
experiment (`bank_marketing_taller1_seeds`) so the replicates cannot contaminate the main
comparison table. Report mean, std, min and max of validation AP lift per configuration.

Note on what this measures: the temporal split is deterministic (by position), so it does
not move with the seed. This is **training variance only** and does not capture sampling
variance of the data, which would require a rolling-origin or bootstrap scheme.

**Decision criterion, fixed in advance.**

- If the per-seed ranges of the top two configurations **overlap**, the ordering is not
  established. The selection argument then rests entirely on the overfit gap, and the
  README must say the lift ranking does not separate them.
- If the ranges are **disjoint**, the ordering is real at this sample size and the
  selection stands on the primary metric as originally declared.

Either way the selected model does not change — it was chosen on a rule fixed before test
was ever consulted, and re-selecting now would be exactly the post-hoc move this log exists
to prevent. What changes is the *strength of the claim* the README is allowed to make.

---

## RESULT P2 — hypothesis REFUTED: the ranking is real

Run after the pre-registration above was committed. 6 configurations × 5 seeds (42–46),
`temporal`/`nomacro`, 30 replicate runs in `bank_marketing_taller1_seeds`.

| configuration | lift mean | std | min | max | overfit gap |
|---|---|---|---|---|---|
| `rf_depth10` | **2.1845** | 0.0160 | 2.1708 | 2.2105 | −0.0279 ± 0.0016 |
| `rf_depth20` | 2.0985 | 0.0128 | 2.0855 | 2.1158 | **+0.2845** ± 0.0025 |
| `hgb_lr0.03_deep` | 1.9818 | 0.0595 | 1.9149 | 2.0670 | +0.0327 ± 0.0149 |
| `hgb_lr0.1` | 1.9709 | 0.0446 | 1.9289 | 2.0429 | +0.0368 ± 0.0096 |
| `logreg_balanced_C0.05` | 1.9557 | 0.0000 | 1.9557 | 1.9557 | −0.0528 ± 0.0000 |
| `logreg_balanced_C1` | 1.9339 | 0.0000 | 1.9339 | 1.9339 | −0.0426 ± 0.0000 |

**I predicted the top-2 ranges would overlap. They do not.** `rf_depth10`'s worst seed
(2.1708) beats `rf_depth20`'s best (2.1158); the means are separated by 5.93 pooled
standard deviations. The ordering is established at this sample size, and the selection
therefore stands on the primary metric exactly as declared — it does not need the overfit
gap as a crutch.

The README previously stated that "differences below ~0.1× should not be read as real" and
that the top-2 ordering was "within plausible seed noise". That was an assertion, never a
measurement, and it was wrong: training variance here is 0.013–0.016× for the tree
ensembles, roughly six times smaller than the gap it was supposed to explain away. Corrected.

**Secondary observations.**

- Both logistic configurations have **exactly zero** variance. `lbfgs` on a fixed design
  matrix is deterministic and `random_state` never gets used, which is the expected result
  and a cheap sanity check that the sweep is actually varying what it claims to vary.
- Boosting is the **noisiest** family (std 0.045–0.060, 3–4× the forests). `early_stopping`
  carves its own internal validation slice by seed, so the stopping point moves. Worth
  knowing before anyone reads a single boosting run as a precise number.
- `rf_depth20`'s overfit gap is +0.2845 ± 0.0025 — extremely stable. Its memorisation of
  the training period is a structural property of the configuration, not a seed artifact.

**What does not change.** The selected model, the test score, and the headline finding. The
candidate was fixed by a rule declared before test was consulted, and re-selecting now
would be the post-hoc move this log exists to prevent. What changed is the strength of the
claim the README is allowed to make about *why* it won.

---

## Note on the commit history

The history was reorganised into thematic commits on the same day the work was done. The
rebuilt tree is byte-identical to the one it replaced — only the grouping changed, nothing
was added or removed — and the original is preserved under the `original-history` tag.

No commit date was forged. Every commit carries its real timestamp, which means the whole
history sits within one working session; that is simply what happened.

The property that makes the pre-registrations evidence is preserved and can be checked:

```bash
git show <pre-register-P1>:DECISIONS.md | grep -c '^## RESULT P1'   # 0
git ls-tree -r --name-only <pre-register-P1> | grep -c nomacro      # 0
git show <pre-register-P2>:DECISIONS.md | grep -c '^## RESULT P2'   # 0
git ls-tree -r --name-only <pre-register-P2> | grep -c seed_sweep   # 0
```

Each pre-registration commit contains the hypothesis and the decision criterion, and
neither the results nor the code and artifacts that produced them. Those arrive in a later
commit. One caveat worth stating plainly: because modules were grouped by theme rather than
replayed change by change, intermediate commits are not all independently runnable — the
tree is only guaranteed complete at `HEAD`.
