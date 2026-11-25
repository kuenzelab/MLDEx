# 08 Statistics

This page explains which estimators we use, how they are clustered, and which claims they
can and can't support. The analysis plan was fixed before the campaign ran; see
[preregistration.md](preregistration.md).

## Clustering

A scenario is one cell of the design, and a campaign is a scenario run with one seed.
Campaigns in the same scenario share their initial draw, and campaigns on the same library
share a landscape. Neither are independent observations, so almost all intervals here come
from a cluster bootstrap, and the choice of cluster makes a difference.

| Cluster | Resampled unit | Used for |
|---|---|---|
| scenario (`dataset × n_start × n_gain × seed`) | design cells | precision of an estimate within this data set |
| landscape (16) | libraries | whether a result generalises to other landscapes |

For questions about generalisation the landscape bootstrap is the right one, and its
intervals are much wider. With only 16 landscapes, intervals that look clear-cut under the
scenario bootstrap often include zero under the landscape bootstrap. The paper reports the
landscape interval for every claim about transfer and says so explicitly when it includes
zero.

## Pooling

All pooled numbers are balanced across libraries: they are the mean of per-library means,
not the mean over all campaigns. Otherwise GB1pairs (536,962 variants and the most
campaigns) would dominate.

## Estimators

**Factor influence** (`factor_sd`). The standard deviation of marginal success across the
levels of a factor, on the risk-difference scale, with a scenario-cluster bootstrap. We use
an SD instead of an ANOVA variance component because it stays interpretable when one factor
has 28 levels and another has 3, and because it doesn't depend on a link function.

**Paired contrasts** (`paired_diff`). The mean of (a − b) over matched cells, where all other
factors are held fixed, bootstrapped over clusters. Matching ensures that a batch-size
contrast really compares batch sizes and not two subsets that differ in other ways.

**Heterogeneity across libraries.** A GEE per library with an independence working
correlation and CR2 bias-reduced standard errors; Cochran's Q summed over the coefficients of
each factor; and I² with the Higgins–Thompson interval. We fit this twice: on the logit
scale, as pre-registered, and with the identity link. The identity fit is needed because a
library with 98% success leads to quasi-complete separation on the logit scale, while the
risk-difference scale is collapsible and doesn't have this problem.

**Significance.** Exact sign-flip tests over the 16 landscapes where the contrast is paired
by landscape, together with a wild cluster bootstrap. With 16 clusters, asymptotic
cluster-robust p-values aren't reliable, while these two tests are.

**Multiple testing.** Holm correction within each family of comparisons, and the number of
tests in the family is reported with each result. We ran 100 covariate tests against
difficulty; the smallest Holm-adjusted p-value is 0.379.

## Transfer

The main question the design was built for is: if you pick the best configuration on a
benchmark, how well does it do on a new landscape? We measure this with leave-one-landscape-
out: rank the configurations on 15 libraries, apply the best one to the 16th, and compare it
with the best configuration for that library.

The gap is 12.1 percentage points at 400 assays. Its landscape-bootstrap interval is −0.4 to
25.8 pp and includes zero. We state this in the paper, because the point estimate on its own
would overstate what 16 landscapes can show.

Holding out more than one landscape at a time makes the gap larger, not smaller:

| Held out together | Folds | Gap at 400 assays | 95% CI |
|---|---|---|---|
| one landscape | 16 | 12.1 pp | −0.4 to 25.8 |
| all assays on the same protein | 14 | 14.2 pp | 1.0 to 28.1 |
| all assays from the same study | 13 | 11.5 pp | −2.0 to 26.7 |

The protein-grouped estimate is the most conservative and the only one whose interval
excludes zero. Two libraries on the same protein, or from the same study, are not really
independent landscapes, and a plain leave-one-out implicitly treats them as if they were.

## Censoring

`prim_at_A` is NaN when a campaign couldn't reach A acquired assays within the 40-cycle cap,
or when it stopped on the secondary target below the primary threshold (this only happens
for GFP and STAB2). We use complete cases and do not impute. How sensitive the two main
contrasts are to the censoring rule was checked separately and is reported in the
Supporting Information.

## The stopping rule as a confounder

By default a campaign stops after 10 cycles without improvement. This rule interacts with
batch size, since small-batch campaigns have more chances to stall. Under the default
protocol a batch-size contrast therefore mixes up "what batch size is best" with "how the
stopping rule affects small batches".

Instead of arguing about this, we measured it. A separate patience-free arm (4,608
campaigns, `n_cancel = 40`, each run to exactly 400 acquired assays) removes the rule. The
batch-size crossover is still there, at about 220 acquired assays (223.8 in
`PAT_contrasts.csv`, rounded to the nearest ten, which is about as precise as four batch
sizes allow). Any comparison of batch sizes beyond 100 assays should be read against this
arm rather than the default one.

## Determinism

All bootstraps are seeded. Each analysis program has one entry point that runs its stages in
a fixed order, so a single seeded generator per module gives deterministic results. Running
the pipeline again on the same run log gives the same numbers, and we checked this: 90 of
the 91 derived files are byte-identical, and the last one differs in the 16th significant
digit of one bootstrap bound.

## What the statistics don't show

- They don't show that the top combinations are equal. They show that the differences
  between them are below the resolution of this design, which is a weaker statement.
- They don't extend beyond 16 landscapes. The landscape bootstrap sets the width of the
  claim, and it is wide.
- We make no causal claim about why some landscapes are harder. The covariate analysis was
  exploratory and found nothing that survives correction for multiple testing.
