# 09 — Statistics

What the estimators are, what they cluster on, and which claims they can and cannot carry.
The plan was fixed before the campaign ran: [preregistration.md](preregistration.md).

## The two units that matter

A **scenario** is a cell of the design; a **campaign** is a scenario at one seed. Campaigns
within a scenario share an initial draw, and campaigns within a library share a landscape.
Neither is an independent observation, so almost every interval here is a cluster bootstrap,
and which cluster is chosen changes the answer.

| cluster | what it resamples | used for |
|---|---|---|
| scenario (`dataset × n_start × n_gain × seed`) | the design cells | precision of an estimate *within this corpus* |
| landscape (16) | the libraries themselves | whether a claim generalises to another landscape |

**The landscape bootstrap is the honest one for generalisation, and it is much wider.** With
16 landscapes, intervals that look decisive under a scenario bootstrap often include zero
under a landscape bootstrap. The paper reports the landscape interval wherever the claim is
about transfer, and says so when it includes zero.

## Pooling

Every pooled number is **library-balanced** — the mean of per-library means, not the mean
over campaigns. Otherwise GB1pairs (536,962 variants, the most campaigns) would speak for the
corpus.

## The estimators

**Factor influence** (`factor_sd`). The between-level standard deviation of marginal success
on the risk-difference scale, with a scenario-cluster bootstrap. Reported as an SD rather than
an ANOVA component because it stays interpretable when a factor has 28 levels and another has
3, and because it does not depend on a link function.

**Paired contrasts** (`paired_diff`). Mean of (a − b) over **matched cells** — every other
factor held fixed — then bootstrapped over clusters. Matching is what makes a batch-size
contrast a batch-size contrast rather than a comparison of two differently composed
subpopulations.

**Heterogeneity across libraries.** Per-library GEE with an independence working correlation
and **CR2 bias-reduced** standard errors; Cochran's Q summed over each factor block's
coefficients; I² with the Higgins–Thompson test-based interval. Fitted twice: on the logit
scale, as pre-registered, and on the identity link. The identity fit is not decoration — a
library at 98% success induces quasi-complete separation on the logit scale, and the
risk-difference scale is collapsible and immune to it.

**Significance.** Exact sign-flip tests over the 16 landscapes where the contrast is
landscape-paired, and a wild cluster bootstrap alongside. With 16 clusters, asymptotic
cluster-robust p-values are not trustworthy and these two are.

**Multiplicity.** Holm correction within each comparison family, and the number of tests in
the family is reported with the result. 100 covariate tests were run against difficulty; the
smallest Holm-adjusted p is **0.379**.

## Transfer: the question the design was built for

"Pick the best configuration on a benchmark, apply it to a new landscape" is measured by
**leave-one-landscape-out**: rank configurations on 15 libraries, apply the winner to the
16th, and compare against that library's own best.

The gap is **12.1 pp** at 400 assays. Its landscape-bootstrap interval is **−0.4 to 25.8 pp**,
which includes zero — stated in the paper rather than buried, because the point estimate on
its own would overstate what 16 landscapes can establish.

Holding out more than one landscape at a time makes it worse, not better:

| held out together | folds | gap at 400 assays | 95% CI |
|---|---|---|---|
| one landscape | 16 | 12.1 pp | −0.4 to 25.8 |
| all assays on the same **protein** | 14 | 14.2 pp | 1.0 to 28.1 |
| all assays from the same **study** | 13 | 11.5 pp | −2.0 to 26.7 |

The protein-grouped estimate is the conservative one and the only one whose interval excludes
zero. Two libraries on the same protein, or from the same study, are not independent
observations of "a landscape", and an ungrouped leave-one-out quietly assumes they are.

## Censoring

`prim_at_A` is NaN where a campaign could not reach A acquired assays within the 40-cycle cap,
or where it stopped on the secondary target below the primary threshold (GFP and STAB2 only).
Complete-case, not imputed. The sensitivity of the two headline contrasts to the censoring
rule is a separate analysis — `archive/analysis_stage1/34_censoring_contrasts.py`.

## The stopping rule as a confound

The default protocol stops after 10 idle cycles. That rule interacts with batch size: a
small-batch campaign gets more chances to stall. A batch-size contrast under the default
protocol therefore confounds "how large a batch should be" with "how the patience rule
treats small batches".

This is not argued away, it is **measured**. A separate patience-free arm — 4,608 campaigns,
`n_cancel = 40`, every campaign run to exactly 400 acquired assays — removes the rule. The
batch-size crossover survives it, at about **220 acquired assays** (223.8 in
`PAT_contrasts.csv`; the manuscript quotes it to the nearest ten, which is the resolution
four batch sizes support). Anything comparing batch sizes
beyond 100 assays should be read against that arm, not the default one.

## Determinism

Every bootstrap is seeded. `tools/figures/mldex_final_figures.py` seeds **per figure**, from the
figure's own name, so re-rendering one figure gives the same jitter and the same intervals
regardless of which other figures ran in the same process — a single module-level generator
made each figure depend on the ones before it. Every table tool is a single entry point that
runs its stages in a fixed order, so one module-level seeded generator is deterministic there.

## What the statistics do not do

- They do not establish that leading combinations are **equal**. They establish that the
  differences between them are **below this design's resolution**, which is a weaker and more
  honest statement.
- They do not extrapolate past 16 landscapes. The landscape bootstrap is the width of the
  claim, and it is wide.
- No causal claim is made about why a landscape is hard. The covariate analysis is
  exploratory and returned nothing that survives multiplicity.
