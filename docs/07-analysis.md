# 07 Analysis

This page describes how the cycle-level campaign logs are turned into the results reported
in the paper. It takes two commands, and neither of them makes any plots:

```bash
bash scripts/04_reduce.sh      # cycle logs   -> one row per campaign
bash scripts/05_analysis.sh    # that parquet -> results/derived/final/*.csv
```

Neither step imports matplotlib, so the analysis runs in an environment with statsmodels and
no plotting libraries.

Both steps are deterministic. Running them on the archived log reproduces the deposited
tables byte for byte.

## Step 1: reduction

`tools/mldex_reduce.py` reads all `mldex_master*.csv` files (the first campaign) and
`mldex_remaining.shard*.csv` files (the resumed campaign), keeps each campaign once, and
computes the following from its trajectory:

| Column | Meaning |
|---|---|
| `sec_final` | secondary endpoint (0.95 × library max) at the end of the campaign |
| `prim_final` | primary endpoint (top 0.1 percentile) reached at any cycle |
| `prim_at_start` | the initial set already contained a primary target |
| `sec_at_A`, `prim_at_A` | reached within A ∈ {100, 200, 400} acquired assays |

Two details are worth knowing:

- The percentile threshold is recomputed per library from the data as the campaign loaded
  it. This puts it on the same scale as the trajectory, rather than on a separately
  normalised one.
- A campaign can appear both in a parent shard and in a salvage or sub-shard copy. We keep
  the record with the most cycle rows. Where both are complete, they are identical.

`prim_at_A` is NaN when the campaign can't reach A assays within the 40-cycle cap, or when it
stopped on the secondary target before reaching a primary threshold that lies above it. These
cases are treated as censored and are not imputed.

## Step 2: the analysed population

The reasons for these exclusions are in [04 Benchmark design](04-benchmark-design.md). In
numbers:

| Step | Campaigns |
|---|---|
| in the log | 557,143 |
| drop `gaussian_process` | 516,068 |
| drop campaigns whose initial set contained a target | 365,563 |
| of those, guided (greedy or EI) | 243,708 |

Of the 557,171 designed scenarios, 28 are missing from the log. Fourteen are `LinAlgError`
numerical failures on RASK and STAB1, and fourteen are SVR campaigns on GB1pairs that ran out
of wall time; these are two separate groups. In the worst case, where every missing campaign
would have succeeded and none of the comparators did, any success rate could change by at
most 0.005 percentage points. We report this bound rather than ignoring the gap.

## Step 3: the tables

`scripts/05_analysis.sh` runs nine stages that write to `results/derived/final/`:

| Stage | Program | Output |
|---|---|---|
| 1 | `mldex_final_tables.py` | `T0`–`T7`: library table, factor ranking, transfer gap, contrasts, covariates |
| 2 | `mldex_extra_tables.py` | `E1`–`E6`: per-library details |
| 3 | `mldex_positive_results.py` | `P1`–`P3`: what guidance buys, selection rules, recovery |
| 4 | `mldex_config_guide.py` | `config_A100/`, `config_A400/`: the configuration guide |
| 5 | `mldex_group_transfer.py` | `G1`: the transfer gap with stricter held-out groups |
| 6 | `mldex_full_matrix_table.py` | `E6_all_combos_by_library.csv`: all 10,752 cells |
| 7 | `mldex_patience.py` | `PAT`: the patience-free arm |
| 8 | `mldex_zeroshot_baseline.py` | `zeroshot.csv`: the zero-shot comparator |
| 9 | `mldex_comparators.py`, `mldex_audit.py` | `R1`–`R4` and `R_quantities.json`, then the independent audit |

The file prefixes are fixed: `T` main tables, `E` extra, `P` positive results, `R`
comparators, `G` grouping, `PAT` patience, `AUDIT` audit.

### A flag that changes the numbers

`mldex_config_guide.py` has an `--include-esmc` option, which the published guide does not
use. ESM-C is part of the design but left out of the separability analysis, because its
read-out layer was chosen on held-out data while all other language models use their
standard read-out. The guide therefore covers 27 × 8 = 216 combinations, not 224. If you
want ESM-C included, look at `E4_recommendations_with_esmc.csv`, which stage 2 produces.
Adding the flag changes the reported numbers, because it answers a different question.

### The stage that needs more than the run log

Stage 8 scores variants using a cached language-model matrix, so it needs the feature cache
and not just the log. The archive includes the resulting `zeroshot.csv`. Set
`MLDEX_RESCORE_ZEROSHOT=1` to recompute it from a cache you built yourself.

## Step 4: the audit

`tools/mldex_audit.py` recomputes all main numbers from the run log, independently of the
programs that produced the tables. It writes `AUDIT_report.json`,
`AUDIT_headline_estimates.csv` and `AUDIT_thin_cells.csv`. It is a real cross-check, and it
has caught disagreements before; when that happens, one of the two calculations is wrong.
Please keep it in the pipeline.

`AUDIT_thin_cells.csv` lists design cells with fewer campaigns than planned: 9 of 3,584,
none of them empty.

Next: [08 Statistics](08-statistics.md) describes the estimators.
