# Pre-registration — MLDEx expansion, library set `MLDEx` (Story A)

Author: Raj · License: MIT · Status: **fixed before any run of the expansion**

Everything below is settled in advance. Where a decision is not settled, it says so and
says what settles it; a placeholder here is a commitment to fill it before launch, not a
licence to choose after seeing results.

The published four-library corpus (`MLDEx-145k`) is a completed study with its own
pre-registration. This document governs the **expansion** and supersedes nothing already
reported.

---

## 1. Hypotheses — this is Story A

**Story A is the study.** Its primary claim is established or refuted by the design. The
epistasis-covariate work is a *pilot* carried alongside it and is **not a gating requirement
for publication**: if it returns nothing, Story A is unaffected and is reported as it stands.

**H1 — PRIMARY. Decision-ranking heterogeneity across the 16 libraries.** The ordering of
configuration decisions by influence on campaign success is not constant across libraries.

*Test.* Fit each factor within each library; test homogeneity of the 16 per-library estimates
with Cochran's Q, cluster-robust standard errors CR2-corrected for the group count each fit
rests on. Report I² with its interval as the primary quantity; Q's p-value is subordinate,
because at this run count the homogeneity test is saturated and separates "not exactly equal"
from "exactly equal" rather than measuring how unequal.

*Confirmed if* homogeneity is rejected for a majority of the five factors under study-wide
multiplicity control **and** the I² intervals for the modelling factors exclude the
moderate-heterogeneity boundary. Both, not either.

**H2 — SECONDARY. Target density is not the explanation.** Between-library variation in
decision ranking is not accounted for by target density alone.

*Test.* Density as the sole library-level covariate, **evaluated at the SECONDARY endpoint**.
This is forced by §3.1 and is recorded here rather than discovered later: under the primary
percentile endpoint the target count is 0.1% of the library by construction, so density is
constant across all 16 (100.0-230.0 per 10^5) and H2 would be vacuous. Density only varies
under the fraction-of-maximum endpoint, so that is where it is tested. Difficulty is measured on the **guided
arms only** — a uniformly random arm's success rate is close to a restatement of density, so
including it builds the covariate into the outcome. This is a change from the published
corpus, where the equal-weight average over three policies gave a different library ordering.

**H3 — TERTIARY, EXPLORATORY PILOT. The epistasis covariate.** Whether an epistasis measure
computed before a campaign relates to which decision dominates.

**Scope is fixed here and is narrow.** The pilot runs on the **combinatorial subset only** —
the 11 libraries with `library_type: combinatorial` in `config/libraries.yaml`. The five
substitution libraries contribute **no epistasis value at all**: not zero, not a default, a
null that survives into the covariate table and is excluded from the model. A full
substitution scan does not sample the combinations that make an additive-model residual mean
what it is meant to mean — its multi-mutants are an opportunistic tail, not a designed block.
PHOT is the limiting case: one of its 165,407 multi-mutants has all its constituent singles
measured, coverage 6×10⁻⁶.

*Reported quantity.* The **achieved worst pairwise |ρ|** among the covariates over the
combinatorial subset, recorded in `config/libraries.yaml` before launch. The paper states
"this design identifies a covariate model to worst-|ρ| = X", or reports the pilot as null.
Either outcome is a complete result. **No claim in the abstract rests on H3.**

## 2. Design

28 representations × 9 regressors × 4 initial set sizes × 4 assay batch sizes × 3 acquisition
policies × 3 seeds × 16 libraries = **580,608 campaigns**.

The 16 are fixed in `config/libraries.yaml`: 11 combinatorial, 5 substitution, spanning
binding, activity, organismal fitness and stability, from 2,638 to 536,962 variants. Every
accession is verified against the ProteinGym 1.3 catalogue; see
`docs/library_verification.md` for what was requested, what exists, and what does not.

Analysis unit is the **scenario** — (library × n_start × n_gain × seed) — not the run.
Every interval resamples scenarios. Where the design is a fixed factorial rather than a
sample, both headline contrasts are additionally re-tested with a wild cluster bootstrap and
an exact cluster sign-flip randomisation test, and all three must agree in verdict.

---

## 3. Decisions fixed here

### 3.1 Endpoint

**Primary: the top 0.1 percentile of the library. Secondary: 0.95 of the library maximum.**

This inverts the published corpus's convention, deliberately, and the reason is H1. A
fraction-of-maximum endpoint makes the target count a property of the score distribution's
upper tail rather than of the design: in the published corpus it gave PHOT two target
variants and GB1 one, and a contrast between two near-zero success rates is arithmetic, not
evidence. Across 16 libraries spanning 2,638 to 536,962 variants that variation would be far
worse, and H1 is a comparison *between libraries* — it needs an endpoint that means the same
thing in each. A percentile endpoint fixes the target fraction by construction.

The 0.95-of-maximum endpoint is retained as secondary and reported alongside every headline
contrast, because it is the published corpus's convention and continuity with it is worth the
column.

**Floor rule.** Any contrast where the better arm reaches under 5% success is **suppressed,
not tested**, under either endpoint.

### 3.2 Population construction and seeding — ONE rule, and it does NOT branch

**Uniform seeding from the whole library, on every library, both `library_type` values.**

`library_type` is permitted to branch this rule and **it does not**. The decision is recorded
here rather than left open, because a branch decided after inspecting the libraries is
exactly the per-library choice this document exists to prevent.

Why no branch. A stability-stratified pool is undefined without a ΔΔG column, and 11 of the
16 are combinatorial libraries that carry none; a rule undefined on two thirds of the set
cannot be the common rule. Uniform seeding is defined identically for both types, needs no
per-library input, and makes the seeding term constant across the between-library comparison
that H1 rests on. Branching would put a known confounder — different seed-pool construction —
alongside the factor whose between-library variation is the primary claim.

What `library_type` DOES control, both fixed here:

1. **Epistasis** — computed for `combinatorial`, **null for `substitution`**. Never a
   default, never zero, never a filled NaN (§1, H3).
2. **`site:` / `delta:` encoding mutation-count cap** — fixed at `n_sites` for
   `combinatorial`; protein-length-dependent for `substitution`, as in the published Table S3
   logic.

**No stability prefilter is applied to any library.** The published study established that a
prefilter on a predicted property can silently decide a benchmark — it removed half of PHOT's
target set on a criterion evaluated for 24.6% of that library, and on GB1 a fixed-backbone
calculation would delete every variant clearing the success threshold. Applying one to 16
libraries would require auditing 16 criteria; not applying one requires nothing and removes
the failure mode.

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
| H3 | no covariate surviving multiplicity control at the achieved worst-|ρ| — **reported as a null result, not dropped, and not gating publication** |

---

## 5. Deviations

Any deviation from this document is recorded in CHANGES.md with its date and reason, before
the affected analysis is run.

**2026-08-24 -- `gaussian_process` dropped from the remaining campaign.** 63.7% of the
64,512 GP scenarios are complete (41,075); the remaining 23,437 will not be run. Reason: the
estimator's O(n^3) refit cost, known in advance from the published corpus (27.7% of total
compute for tied-worst success rate) and confirmed disproportionate to what remains of the
budget by a real pilot (zero of 180 AAV2 scenarios completed in 2 CPU-hours per scenario x 38
concurrent, 58.7 CPU-hours spent). Not a response to GP's observed success rate in this
expansion -- that number is not what triggered the decision. Coverage is uneven by library
(27.5% on AAV2 to 100% on GFP) rather than uniform; no `(library, n_start, n_gain, seed)`
cell has zero GP support. Full coverage table, the Table-S37-style worst-case bound on every
marginal GP feeds (I², the regressor-vs-representation contrast of §3.3, per-library GEE
fits), and the specific limitation this creates for any 16-library extension of the
calibrated-vs-bootstrap-uncertainty comparison (`body.tex` \S\ref{sec:acq}) are in
`CHANGES.md` and `GP_COVERAGE_ANALYSIS.md`.

This changes H1's regressor-factor input for the affected libraries but not the design of
H1 itself: it was pre-registered as a test across all five factors including regressor, and
that test still runs on whatever completed data exists, per this document's own convention
that a null or partial result is reported, not dropped (§4).

## 6. Open before launch

1. ~~Final library set~~ — **fixed**: `config/libraries.yaml`, 16 entries, every accession
   verified against the ProteinGym 1.3 catalogue.
2. ~~Achieved worst-|ρ|~~ — **measured: 0.567** (epistasis vs local optima), over the
   covariate set fixed in `config/libraries.yaml`. Epistasis is decorrelated from library
   size at ρ = −0.10, against +0.80 in the four-library pilot: the collinearity that made
   the pilot unidentifiable is broken.
3. ~~ProteinGym 1.3 archive retrieval date and MD5~~ — **done, 2026-08-10**, from Zenodo
   10.5281/zenodo.15293562; all three MD5s verified. Structures available for 16/16.
4. ~~Whether the six absent combinatorial landscapes are ingested~~ — **deferred by
   decision, 2026-08-10.** Not required for Story A. Revisited only in a future Story-B pass
   and only if the H3 pilot on the present set justifies the curation risk. Not pursued now.
