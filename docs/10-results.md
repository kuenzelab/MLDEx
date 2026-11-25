# 10 Results

The main findings, each with its numbers and the file it comes from. All values here are
read from `results/derived/final/`; none were typed in by hand.

## 1. ML guidance helps, but modestly and not everywhere

Here the budget counts all assays, including the initial set, and guided campaigns are
compared with random screening at the same total budget:

| Initial set | Acquired | Total assays | Guided | Screening | Ratio |
|---|---|---|---|---|---|
| 100 | 100 | 200 | 44.6% | 19.9% | 2.2× |
| 100 | 400 | 500 | 71.3% | 42.2% | 1.7× |
| 500 | 100 | 600 | 70.7% | 48.3% | 1.5× |
| 1000 | 100 | 1100 | 76.5% | 68.1% | 1.1× |

The advantage is clear with a small initial set and almost disappears with a large one.
After screening 1,000 random variants you have usually already found something.

If you count only acquired assays and compare with the simulated random arm instead of the
analytical screening curve, the same data give a 5.0× advantage at 100 assays and an 8.1×
saving in assays. That version makes the method look better in two ways: the initial set is
free, and the random arm is held back by the same plateau rule as the guided arms. The
number based on total assays is the one we recommend quoting.

`R1_total_assay_comparison.csv`, `P1_guidance_*.csv`

## 2. A zero-shot ranking does as well as guided campaigns at the same total budget

Here variants are simply screened in the order of a zero-shot language-model score, without
any training:

| Total budget | Zero-shot screening | Guided | Difference |
|---|---|---|---|
| 200 | 56.2% | 44.6% | −11.7 pp |
| 500 | 71.9% | 71.3% | −0.5 pp |
| 600 | 75.0% | 76.1% | +1.1 pp |

At a small budget the zero-shot ranking is actually better. We think this says more about
the uniform random initial set than about MLDE itself: a campaign that spends its first 100
assays on random variants ignores information that was available for free. Whether using the
zero-shot ranking to pick the initial set would close the gap is an open question that this
design can't answer.

`R2_zeroshot_T*.csv`, `zeroshot.csv`

## 3. The best configuration doesn't transfer, and no selection rule fixes that

We rank configurations on 15 landscapes and apply the best one to the 16th:

- the gap to that landscape's own best configuration is 12.1 pp at 400 assays
  (landscape bootstrap −0.4 to 25.8, which includes zero)
- holding out all assays on the same protein: 14.2 pp (1.0 to 28.1)
- the best possible choice reaches 98.7%, the overall leader's pick 77.1%, and the median
  configuration 78.7%

We tried four selection rules: highest mean success, best worst case, best mean rank, and
most often in the top 10%. The last one does best (88.4% compared with the leader's 77.1%),
but its advantage has a landscape-bootstrap interval of −16.2 to +10.0 pp. So it isn't a rule
you can rely on; it just happened to work on these 16 landscapes.

Choosing within a campaign doesn't work either, even when the selector is given the
cycle-1 ranking quality of every combination on its own campaign, information a real
selector would never have.

`T4_lolo.csv`, `T3_between_library_agreement.csv`, `P2_selection_*.csv`, `P3_recovery.csv`, `G1_group_transfer_summary.csv`

## 4. Rules about the budget do transfer

Unlike the choice of configuration, rules about how to spend the budget do generalise. The
batch-size effect flips sign as the budget grows, on every landscape:

| Budget (acquired assays) | Batch 10 − batch 100 | Landscapes favouring small batches |
|---|---|---|
| 100 | +8.1 pp | 16 / 16 |
| 200 | −1.9 pp | 7 / 16 |
| 300 | −10.7 pp | 0 / 16 |
| 400 | −16.9 pp | 0 / 16 |

Small batches are better early on and large batches later. Exact sign-flip and wild cluster
bootstrap p-values are below 0.0001 at 100, 300 and 400 assays.

This still holds without the stopping rule. The default protocol stops after 10 cycles
without improvement, which is harder on small batches, so the default contrast is confounded
by design. A separate patience-free arm (4,608 campaigns, each run to exactly 400 acquired
assays) shows the same reversal, +11.6 pp at 100 and −11.1 pp at 400, with the switch at
about 220 acquired assays.

`T5_contrasts.csv`, `T5_crossover.csv`, `E5_best_batch_by_budget.csv`, `PAT_contrasts.csv`

## 5. Language-model features help in some settings, and cost separates the top configurations

At 400 assays, language-model features add +5.0 pp overall (4.1 to 5.7), but how much
depends strongly on the setting:

| Setting | PLM gap | 95% CI |
|---|---|---|
| with LightGBM | +20.1 pp | 18.3 to 22.1 |
| with elastic net | +0.6 pp | −1.3 to 2.3 |
| initial set 100 | +5.5 pp | 4.2 to 6.7 |
| initial set 1000 | −1.4 pp | −2.7 to −0.0 |

Language-model features are most useful together with a tree ensemble and a small initial
set, and stop helping when the initial set is large.

Among the top combinations, cost differs much more than success. At 400 assays ProstT5 + RF
reaches 89.7% for 2.86 CPU hours per landscape, SaProt-650M + ridge reaches 88.4% for 0.016,
and `delta:ProtT5` + elastic net reaches 88.4% for 0.030. That's a 180-fold difference in
compute for a 1.3 pp difference in success.

`E1_plm_gap_per_library.csv`, `config_A400/`, `E4_recommendations_with_esmc.csv`

## 6. The top combinations can't be separated at this resolution

The differences between the top combinations are smaller than the design can resolve. This
doesn't mean they are equal. It means 16 landscapes and 3 seeds, with this amount of multiple
testing, aren't enough to tell them apart. A larger design might be.

In practice this is useful: if the leaders can't be separated on success, choose by cost,
where the difference is 180-fold.

## 7. No measured landscape property predicted which choice mattered most

Target density doesn't explain how difficult a landscape is for the guided strategies
(Spearman 0.36, p = 0.17), and across 100 covariate tests the smallest Holm-adjusted p-value
is 0.379. This analysis was pre-registered as exploratory, and we report the null result as
it is.

Which choice matters most still depends on the landscape: factor influence varies strongly
between libraries, with I² above 95% for representation, regressor and acquisition, compared
with 48–54% for the two experimental factors.

`T1_factor_sd_by_library.csv`, `T2_heterogeneity_cr2.csv`, `T7_covariates.csv`, `final_info.json`

## Summary

The main conclusion is not "use configuration X". It is that a benchmark can't tell you the
best configuration for your protein, because the ranking depends on the landscape and doesn't
carry over. It can, however, tell you how to spend your budget, because those rules do carry
over. A reasonable default is a cheap representation with a cheap regressor, small batches
early and larger ones later, and a zero-shot ranking instead of a random draw for the initial
set.
