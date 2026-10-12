# 12 — Results

The findings, each with its number and the file that produced it. Every value here is read
from `results/derived/final/`; nothing is transcribed.

## 1. Guidance helps — modestly, and conditionally

Charged in **total** assays (initial set included) against random screening at the same total
budget:

| initial set | acquired | total assays | guided | screening | fold |
|---|---|---|---|---|---|
| 100 | 100 | 200 | 44.6% | 19.9% | 2.2× |
| 100 | 400 | 500 | 71.3% | 42.2% | 1.7× |
| 500 | 100 | 600 | 70.7% | 48.3% | 1.5× |
| 1000 | 100 | 1100 | 76.5% | 68.1% | **1.1×** |

The advantage is real at a small initial set and nearly gone at a large one — once you have
screened 1,000 variants at random you have usually already found something.

Counting **acquired** assays only, and against the measured random arm rather than the
analytic screening curve, the same data read as 5.0× at 100 assays and an 8.1× assay saving.
That framing flatters the method twice over: it does not charge for the initial set, and the
random comparator is handicapped by the same plateau rule the guided arms enjoy. The total-
assay number is the one to quote.

`R1_total_assay_comparison.csv`, `P1_guidance_*.csv`

## 2. A label-free zero-shot ranking matches guided campaigns at equal total budget

Screening variants in order of a zero-shot language-model score, no training at all:

| total budget | zero-shot screening | guided | difference |
|---|---|---|---|
| 200 | 56.2% | 44.6% | **−11.7 pp** |
| 500 | 71.9% | 71.3% | −0.5 pp |
| 600 | 75.0% | 76.1% | +1.1 pp |

At a small budget the label-free ranking is *better*. Read this as an indictment of **uniform
seeding**, not of MLDE: a campaign that spends its first 100 assays on a uniform random draw
has wasted information that was free. Whether folding the zero-shot ranking into the initial
set recovers the difference is open, and this design cannot answer it.

`R2_zeroshot_T*.csv`, `zeroshot.csv`

## 3. Configuration choice does not transfer, and no selection rule repairs it

Rank configurations on 15 landscapes, apply the winner to the 16th:

- the gap to that landscape's own best is **12.1 pp** at 400 assays
  (landscape bootstrap **−0.4 to 25.8**, which includes zero)
- holding out all assays on the same **protein**: **14.2 pp** (1.0 to 28.1)
- the oracle reaches 98.7%, the corpus leader's pick 77.1%, the median configuration 78.7%

Four selection rules were tried — highest mean success, best worst case, best mean rank, most
often in the top decile. The last does best (88.4% versus the leader's 77.1%), but its
advantage has a landscape-bootstrap interval of **−16.2 to +10.0 pp**. It is not a rule you
can rely on; it is a rule that happened to do well on these 16.

Selecting *within* a campaign fails too, even when the selector is handed the cycle-1 ranking
quality of every combination on its own campaign — information no real selector could see.

`T4_lolo.csv`, `T3_between_library_agreement.csv`, `P2_selection_*.csv`, `P3_recovery.csv`, `G1_group_transfer_summary.csv`

## 4. Budget-level rules do transfer

Unlike configuration choice, the rules about *how to spend* generalise. The batch-size effect
reverses with the assay budget, on every landscape:

| budget (acquired assays) | batch 10 − batch 100 | landscapes favouring small |
|---|---|---|
| 100 | **+8.1 pp** | 16 / 16 |
| 200 | −1.9 pp | 7 / 16 |
| 300 | −10.7 pp | 0 / 16 |
| 400 | **−16.9 pp** | 0 / 16 |

Small batches win early, large batches win late. Exact sign-flip and wild cluster bootstrap
p-values are below 0.0001 at 100, 300 and 400 assays.

**This survives removing the stopping rule.** The default protocol stops after 10 idle
cycles, which treats small batches harshly, so the contrast is confounded by construction. A
separate patience-free arm (4,608 campaigns, every one run to exactly 400 acquired assays)
reproduces the reversal — +11.6 pp at 100, −11.1 pp at 400 — with a crossover at about **220
acquired assays**.

`T5_contrasts.csv`, `T5_crossover.csv`, `E5_best_batch_by_budget.csv`, `PAT_contrasts.csv`

## 5. Language-model features help conditionally, and cost separates the leaders

The PLM advantage at 400 assays is **+5.0 pp** overall (4.1 to 5.7), and the conditioning is
the result:

| condition | PLM gap | 95% CI |
|---|---|---|
| with LightGBM | +20.1 pp | 18.3 to 22.1 |
| with elastic net | +0.6 pp | −1.3 to 2.3 |
| initial set 100 | +5.5 pp | 4.2 to 6.7 |
| initial set 1000 | **−1.4 pp** | −2.7 to −0.0 |

A language model earns its keep with a weak-learner ensemble on a small initial set, and
stops earning it when the initial set is large.

Cost, not accuracy, separates the leading combinations. At 400 assays ProstT5 + RF reaches
89.7% for 2.86 CPU-hours per landscape; SaProt-650M + ridge reaches 88.4% for **0.016**, and
`delta:ProtT5` + elastic net reaches 88.4% for 0.030 — a 180-fold spread in compute across a
1.3 pp spread in success.

`E1_plm_gap_per_library.csv`, `config_A400/`, `E4_recommendations_with_esmc.csv`

## 6. The leading combinations are not separable at this resolution

Differences between the top combinations fall below the design's own resolution bound. That
is **not** a claim that they are equal — it is a claim that 16 landscapes, 3 seeds and this
much multiplicity cannot tell them apart. A larger design might.

The practical consequence is the useful one: if the leaders cannot be separated on success,
pick on cost, and the cost spread is 180-fold.

## 7. Nothing measurable about a landscape predicted which decision mattered

Target density does not explain difficulty under the guided policies (Spearman 0.36,
p = 0.17), and across 100 covariate tests the smallest Holm-adjusted p is **0.379**. This was
pre-registered as exploratory, and it is reported as a null whatever one would have preferred.

Which decision dominates remains a property of the **landscape**: factor influence is
heterogeneous across libraries with I² above 95% for representation, regressor and
acquisition, against 48–54% for the two experimental factors.

`T1_factor_sd_by_library.csv`, `T2_heterogeneity_cr2.csv`, `T7_covariates.csv`, `final_info.json`

## How to read all of this

The benchmark's own conclusion is not "use configuration X". It is that **a benchmark cannot
tell you your configuration** — the ranking is landscape-specific and does not carry over —
while it can tell you how to spend a budget, because those rules do carry over. The honest
default is a cheap representation with a cheap regressor, a small batch early and a larger one
later, and a zero-shot ranking instead of a uniform draw to start.
