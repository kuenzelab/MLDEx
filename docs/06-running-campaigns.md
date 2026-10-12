# 06 — Running campaigns

## Before you start: what it costs

The published campaign is **516,096 designed scenarios** and cost about **650,000 CPU-hours**,
roughly 1.7 CPU-hours per campaign. That is not a laptop job. Most readers want
[09 — Reproducing the results](09-reproducing-the-results.md), which starts from the archived run
log and needs no campaign at all.

If you do want to run one, size it first:

```bash
python tools/estimate_campaign.py
python -m mldex.run.campaign --grid config/campaign_mldex16_nongp.json --estimate
```

Cost is dominated by **library size × representation width**, not by the regressor. GB1pairs
(536,962 variants) against a language model is three orders of magnitude more expensive than
GCN4 (2,638) against one-hot. A grid that looks balanced in scenarios is wildly unbalanced in
time, and that is the single biggest practical trap in this benchmark.

## Running

```bash
bash scripts/03_run_campaign.sh                                    # the published grid
bash scripts/03_run_campaign.sh config/campaign_demo.json out.csv  # something small
```

The script runs a preflight, prints an estimate, and asks before starting. Set `MLDEX_YES=1`
to skip the prompt in a batch job.

Underneath it is one command:

```bash
python -m mldex.run.campaign \
    --grid config/campaign_mldex16_nongp.json \
    --out results/campaign/mldex_master.csv \
    --n-jobs -1 --n-cycles 40
```

| flag | effect |
|---|---|
| `--preflight` | report which representations and regressors this environment can run |
| `--estimate` | scenario count and projected cost; runs nothing |
| `--encode-only` | build the feature cache and stop |
| `--no-precompute` | trust the existing cache, skip validation |
| `--shard i/K` | run shard *i* of *K*, into its own CSV |
| `--time-budget-s N` | stop cleanly after N seconds and exit **75** |
| `--merge` | concatenate the shard CSVs into one |
| `--summarize` | marginal success rates from a finished CSV |

## Always preflight

A representation whose dependency or checkpoint is missing is **skipped, not failed**. That
is the right behaviour for a 500,000-campaign job — one missing checkpoint should not lose a
week — but it means a campaign started without a preflight can quietly return a smaller
design than the grid describes, and nothing tells you until the analysis has holes in it.

```bash
python -m mldex.run.campaign --grid config/campaign_mldex16_nongp.json --preflight
```

## Encoding is a separate step

A campaign never featurises in its inner loop. Each `(library, representation)` pair is
encoded once into `cache/<LIBRARY>__<representation>.X.npy` and memory-mapped by every
campaign that needs it. All 448 pairs are about **694 GB**, so the cache is built as its own
shardable, GPU-side step:

```bash
python -m mldex.run.campaign --grid <grid> --encode-only --shard 0/8
```

ESM-C is encoded from its own environment, because its dependencies cannot coexist with the
sweep environment (see [01 — Installation](01-installation.md)). Its read-out layer is chosen
per library on held-out Spearman **before** any campaign runs — a layer tuned on campaign
outcomes would be a selection effect — and the chosen layers are frozen in
`config/esmc_layers.json`.

## Resuming, and running many at once

Resumption needs no state beyond the output CSV. A campaign's `run_id` is its configuration,
so on start-up the runner reads the CSV, drops the scenarios already in it, and runs the rest.
Interrupt it, re-run the same command, and it continues. Results are flushed every
`--chunk-size` scenarios (default 64), so a kill loses at most that much work.

That is also the whole of the parallelism story. `--shard i/K` splits the grid K ways, each
shard writing its own CSV; `--time-budget-s` makes a shard stop cleanly before a deadline and
exit **75**, meaning "not finished, run me again". Any scheduler that can re-submit on exit
75 and treat other non-zero exits as failures will drive the whole campaign:

```bash
MLDEX_SHARD=3/80 MLDEX_TIME_BUDGET_S=72000 bash scripts/03_run_campaign.sh
```

`--merge` concatenates the shard CSVs at the end.

**Shard by work, not by scenario count.** An even split of scenarios is a wildly uneven split
of time, because cost is dominated by library size × representation width. Sort the grid by
predicted cost — `mldex.simulation.cost_model` does the prediction — and deal the expensive
scenarios out first, or some shards will finish in an hour and others in a week.

This repository ships no submission scripts. The ones the published campaign used were
specific to two particular clusters, their partitions and their accounts, and would mislead
anywhere else.

## Memory

Each worker is pinned to one BLAS/OMP thread, so *N* workers pack onto *N* cores. The thing
that actually kills jobs is the **feature-matrix cache**: a worker holds recently used
matrices, and the widest (GB1pairs against a language model) is ~19 GB each. Workers are
scheduled grouped by `(library, representation)` so a small cache still hits nearly always:

```bash
MLDEX_MATRIX_CACHE_MAX=2 python -m mldex.run.campaign ...
```

Lower it first when workers are being OOM-killed. Lowering `--n-jobs` is the blunter fix.

Predicting over the unlabelled pool used to materialise a full in-RAM copy of the matrix per
worker by fancy-indexing a memmap; it now uses a lazy block-wise view. The fix was proven
bit-identical across every regressor and acquisition before it was trusted — see
[changelog.md](changelog.md).

## Output

One long CSV, one row per cycle per campaign, with the campaign's identity and final outcome
denormalised onto every row. Trajectories and end states both come out of this one file, which
is why the whole corpus is a single table rather than a directory of per-run files.

## What the campaign cost, and where it went wrong

Worth knowing before you spend anything:

- **Preflight, always.** A missing checkpoint silently shrinks the design.
- **A pilot shard before the full allocation.** The published campaign found two bugs that
  way — a `--shard` argument that was parsed but never passed through, so every worker ran
  the whole grid; and a memmap that was fancy-indexed into a 19 GB in-RAM copy per worker.
  Both would have been far more expensive at full scale.
- **Size the tail from the per-run worst case.** The tail of a sweep is the expensive runs by
  construction, so a budget extrapolated from the runs that finished first is always too
  small.

The full history, including what each mistake cost, is in [the changelog](changelog.md).

Next: [07 — Analysis](07-analysis.md) turns these logs into one row per campaign.
