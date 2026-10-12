# 08 — Analysis

From a directory of cycle-level campaign logs to every table the paper reports. Two commands:

```bash
bash scripts/04_reduce.sh      # cycle logs  -> one row per campaign
bash scripts/05_tables.sh      # that parquet -> results/derived/final/*.csv
```

Both are deterministic. Re-running them on the archived log reproduces the deposited tables
byte for byte.

## Stage 1 — reduction

`tools/mldex_reduce.py` reads every `mldex_master*.csv` (the first campaign) and
`mldex_remaining.shard*.csv` (the resumed one), keeps each campaign once, and derives from
its trajectory:

| column | meaning |
|---|---|
| `sec_final` | secondary endpoint (0.95 × library max) as the campaign terminated |
| `prim_final` | primary endpoint (top 0.1 percentile) reached at any cycle |
| `prim_at_start` | the initial set already held a primary target |
| `sec_at_A`, `prim_at_A` | reached within A ∈ {100, 200, 400} **acquired** assays |

Two subtleties that matter:

- The percentile threshold is recomputed **per library, from the data as the campaign loaded
  it**, so it is on the trajectory's own scale rather than on a separately normalised one.
- A campaign can appear in both a parent shard and a salvage or sub-shard copy. The record
  with the most cycle rows wins; where both are complete they are identical.

`prim_at_A` is NaN where the arm cannot reach A assays inside the 40-cycle cap, or where the
campaign stopped on the secondary target before crossing a primary threshold that sits above
it. Censoring is explicit, not imputed.

## Stage 2 — the analysed population

See [04 — Benchmark design](04-benchmark-design.md) for why. In numbers:

| step | campaigns |
|---|---|
| in the log | 557,143 |
| drop `gaussian_process` | 516,068 |
| drop campaigns whose initial set held a target | 365,563 |
| of those, guided (greedy or EI) | 243,708 |

28 designed scenarios are absent from the log out of 557,171: 14 `LinAlgError` numerical
failures on RASK and STAB1, and 14 SVR-on-GB1-pairs campaigns that exceeded their walltime.
These are **two different sets of 14**. Worst case, if every absent campaign would have
succeeded and no comparator did, the bound on any success rate is **0.005 pp** — reported
rather than ignored.

## Stage 3 — the tables

`scripts/05_tables.sh` runs eight stages into `results/derived/final/`:

| stage | tool | writes |
|---|---|---|
| 1 | `mldex_final_tables.py` | `T0`–`T3`: library table, factor ordering, transfer gap, contrasts |
| 2 | `mldex_extra_tables.py` | `E1`–`E6`: per-library detail behind each figure |
| 3 | `mldex_positive_results.py` | `P1`–`P3`: what guidance buys, selection rules, recovery |
| 4 | `mldex_config_guide.py` | `config_A100/`, `config_A400/`: the configuration guide |
| 5 | `mldex_group_transfer.py` | `G1`: the transfer gap under stricter held-out schemes |
| 6 | `mldex_patience.py` | `PAT`: the patience-free arm |
| 7 | `mldex_zeroshot_baseline.py` | `zeroshot.csv`: the label-free comparator |
| 8 | `mldex_revision_numbers.py`, `mldex_audit.py` | `R1`–`R4`, and the independent audit |

Prefixes are stable: `T` headline, `E` extra, `P` positive, `R` revision, `G` grouping,
`PAT` patience, `AUDIT` audit.

### One flag that changes the answer

`mldex_config_guide.py` takes `--include-esmc`. **The published guide does not use it.**
ESM-C is a level of the design but is excluded from the separability claim, because its
read-out layer was chosen on held-out data while every other language model enters with its
conventional read-out — so the guide is built over 27 × 8 = **216** combinations, not 224.
Figure 11's ESM-C row comes from `E4_recommendations_with_esmc.csv`, which stage 2 builds
for exactly that purpose. Adding the flag answers a different question and silently changes
the paper's numbers.

### The two stages that need more than the run log

- **Stage 7** scores variants from a cached language-model matrix, so it needs the feature
  cache rather than the log. The archive ships the resulting `zeroshot.csv`; set
  `MLDEX_RESCORE_ZEROSHOT=1` to recompute it from a cache you have built yourself.
- **`E6_all_combos_by_library.csv`** is written by the figure stage, not here, because it is
  the 10,752-cell table that the full-matrix supplementary figures are drawn from.

## Stage 4 — the audit

`tools/mldex_audit.py` recomputes every headline number **independently of the tools that
produced the tables**, from the run log, and writes `AUDIT_report.json`,
`AUDIT_headline_estimates.csv` and `AUDIT_thin_cells.csv`. It is a cross-check, not a
formatting pass: when it disagreed with the manuscript during the revision, the disagreement
was traced and one of the two was wrong. Keep it in the chain.

`AUDIT_thin_cells.csv` lists design cells with fewer campaigns than the design calls for —
9 of 3,584, none empty.

## Numbers for the manuscript

```bash
bash scripts/07_numbers.sh
```

No result in the paper is typed by hand. `mldex_inject_numbers.py` writes
`manuscript/shared/numbers.tex` from the derived CSVs, and two other tools extend it, each
rewriting its own delimited block. **Order matters** — the injector overwrites the file — and
the script runs them in the right one. A macro added to `numbers.tex` by hand disappears at
the next run without warning; if the text needs a quantity, add it to a generator.

Design constants (40 cycles, the top 0.1 percentile, the four batch sizes) are protocol, not
results, and are written out in the text.

Next: [09 — Statistics](09-statistics.md) for what the estimators actually are.
