# Pre-registration — MLDEx expansion (Story B)

Author: Raj · License: MIT · Status: **fixed before any run of the expansion**

Everything below is settled in advance. Where a decision is not settled, it says so and
says what settles it; a placeholder here is a commitment to fill it before launch, not a
licence to choose after seeing results.

The published four-library corpus (`MLDEx-145k`) is a completed study with its own
pre-registration. This document governs the **expansion** and supersedes nothing already
reported.

---

## 1. Hypotheses, in decreasing order of the support the design can provide

**H1 — primary. Decision-ranking stability.** The ordering of configuration decisions by
influence on campaign success is not constant across libraries.

*Test.* Fit each factor within each library; test homogeneity of the per-library estimates
with Cochran's Q, cluster-robust standard errors CR2-corrected for the group count each fit
rests on. Report I² with its interval as the primary quantity and Q's p-value as
subordinate — at this run count the homogeneity test is saturated and separates "not exactly
equal" from "exactly equal" rather than measuring how unequal.

*Confirmed if* homogeneity is rejected for a majority of the five factors at α = 0.05 with
study-wide multiplicity control, **and** the I² intervals for the modelling factors exclude
the moderate-heterogeneity boundary. Both conditions, not either.

**H2 — secondary. Target density is not the explanation.** Between-library variation in
decision ranking is not accounted for by target density alone.

*Test.* Density enters as the sole library-level covariate. Difficulty is measured on the
**guided arms only** — the uniformly random arm's success rate is close to a restatement of
density, so including it builds the covariate into the outcome. This is a change from the
published corpus, where the equal-weight average over three policies was used and gave a
different library ordering.

*Confirmed if* density leaves the between-library component substantially unexplained.

**H3 — tertiary, EXPLORATORY. The landscape-covariate model.** Some property of the
landscape, measurable before a campaign, predicts which decision dominates.

**This is labelled exploratory and will be reported as exploratory whatever it returns.**
It is not a confirmatory test and no claim in the abstract will rest on it. The reason is
stated rather than hedged: in the published four-library corpus every candidate covariate is
collinear — epistasis with library size at Spearman +0.80, epistasis with navigability at
+1.00, size with seed-to-target distance at +0.95 — so the model is unidentifiable there,
and sixteen libraries do not fix that unless they are chosen against the collinearity.

*Reported quantity.* The **achieved worst pairwise |ρ|** among the covariates over the
final library set, computed by `mldex.landscape.select_libraries` and recorded in
`config/libraries.yaml` before launch. The paper will state "this design identifies a
covariate model to worst-|ρ| = X" rather than claiming a model the design cannot support.

*Known hole.* PHOT cannot supply an epistasis value at all: one of its 165,407 multi-mutants
has all of its constituent single mutants measured, coverage 6×10⁻⁶. It is excluded from H3
and retained for H1 and H2.

---

## 2. Design

28 representations × 9 regressors × 4 initial set sizes × 4 assay batch sizes × 3 acquisition
policies × 3 seeds × 16 libraries = **580,608 campaigns**.

Analysis unit is the **scenario** — (library × n_start × n_gain × seed) — not the run.
Every interval resamples scenarios. Where the design is a fixed factorial rather than a
sample, both headline contrasts are additionally re-tested with a wild cluster bootstrap and
an exact cluster sign-flip randomisation test, and all three must agree in verdict.

---

## 3. Decisions fixed here

### 3.1 Endpoint

Primary: a revealed variant reaching **0.95 of the library maximum**. Secondary, reported
alongside for every headline contrast: the **top 0.1 percentile** of the filtered library.

Both are reported always, not one chosen after the fact. The reason is a result of the
published study: an endpoint defined as a fraction of the maximum gave PHOT two target
variants and GB1 one, at which point a contrast between two near-zero success rates is
arithmetic rather than evidence. Any contrast where the better arm reaches under 5% success
is **suppressed, not tested**.

### 3.2 Population construction and seeding — ONE rule

**Uniform seeding from the whole library, on every library.**

This resolves the filtered-versus-uniform inconsistency in the published corpus, where the
four benchmark libraries were seeded from a ΔΔG-ordered stability stratum and GB1 uniformly,
because GB1 carries no ΔΔG. The expansion is majority-combinatorial and most combinatorial
libraries carry no ΔΔG either, so a stability-stratified rule is undefined for them; a rule
that is undefined on most of the set cannot be the common rule.

**No stability prefilter is applied to any library.** The published study established that a
prefilter on a predicted property can silently decide a benchmark — it removed half of PHOT's
target set on a criterion evaluated for 24.6% of that library, and on GB1 a fixed-backbone
calculation would delete every variant clearing the success threshold. Applying one to
sixteen libraries would require auditing sixteen criteria; not applying one requires nothing
and removes the failure mode.

Consequence, stated in advance: expansion success rates are **not** comparable run-for-run
with the published corpus. Where the two are compared, the comparison is made on the
unfiltered arm of the published corpus.

Starting sets are drawn with a **stable sort** and a **global seed**, so a run is a function
of (config, seed). See CHANGES.md.

### 3.3 Equalised tuning

**≥10 Optuna trials per tuned hyperparameter**, minimum 20 trials, HPO every 5 cycles.

The published corpus gave every regressor 20 trials regardless of search-space size, so
trials per hyperparameter ran from 20 down to 3.3 and the regressor levels were not equally
searched. That inequality inflates the between-regressor spread, which is the direction that
manufactures the regressor-versus-representation contrast rather than obscuring it. The
allocation per regressor is written into `config/factors.yaml` before launch.

### 3.4 ESMC read-out layer

**ESMC is excluded from the separability claim.**

In the published corpus ESMC entered with a read-out layer chosen on held-out data while
every other language model entered with its conventional final-layer read-out, so any
comparison involving it was between a tuned level and untuned ones. The two ways out are to
sweep every model's layers or to exclude ESMC from the claim. Sweeping 20+ models × 16
libraries × their layers is not affordable alongside a 580,608-run factorial, so ESMC is
retained as a level of the design and excluded from any statement about which combinations
are separable. This is decided here so it cannot be decided after seeing the ranking.

### 3.5 Analysis conventions

Carried forward from the published study, all six fixed before launch:

1. Name the resource held fixed; report per-library alongside any pooled summary.
2. Summarise factors with the between-level standard deviation, not the span.
3. Check any stratification claim on the collapsible risk-difference scale.
4. State the assay budget an effect is read at; report a contrast across budgets.
5. State each comparison family's resolution bound; price the null arm at its true
   replication.
6. Disclose what preprocessing removes. (Trivially satisfied here: nothing is removed.)

Censoring: runs terminating on the wall-clock limit are reported under all three
conventions — as failures, excluded, and as successes. A sign that the first and third agree
on is settled with respect to censoring.

---

## 4. What would falsify each claim

| claim | falsified by |
|---|---|
| H1 | homogeneity not rejected for a majority of factors, or I² intervals spanning the moderate boundary for the modelling factors |
| H2 | density alone accounting for the between-library component |
| H3 | no covariate surviving multiplicity control at the achieved worst-|ρ| — **reported as a null result, not dropped** |

---

## 5. Deviations

Any deviation from this document is recorded in CHANGES.md with its date and reason, before
the affected analysis is run.

## 6. Open before launch

1. Final library set and its achieved worst-|ρ| → `config/libraries.yaml`.
2. ProteinGym 1.3 archive retrieval date and MD5.
3. Whether the combinatorial landscapes absent from ProteinGym are ingested from primary
   sources, and if so each one's normalisation and wild-type convention.
