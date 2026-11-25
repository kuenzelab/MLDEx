# 12 Troubleshooting

## Installation

**`TypeError: unsupported operand type(s) for |: 'type' and 'NoneType'`**
You are on Python 3.9 or 3.10. The package uses PEP 604 union types and needs 3.11 or newer.
Most likely you are in the `base` environment instead of `mldex`.

**`ModuleNotFoundError: No module named 'mldex'`**
Either `pip install -e .` hasn't been run, or you are running something from `tools/`
without `PYTHONPATH=src`. The scripts in `scripts/` set this for you.

**`conda env create` takes forever or can't solve the environment.** Try `mamba env create`
with the same file. If that also fails, the usual cause is strict channel priority combined
with a pinned CUDA build.

## Data

**`wrong ProteinGym release?`**
`tools/prepare_libraries.py` compares each library's variant count with
`config/libraries.yaml` and stops if they differ. The libraries were selected from release
1.3, and later releases renumber the assays. Download from the pinned Zenodo record rather
than the project's "latest" link. `--allow-count-mismatch` skips the check, but don't use it
for anything you want to compare with the published data.

**`structure <NAME>.pdb not found`**
Only the structure-based representations need it. Everything else will still run.

## Campaigns

**A representation is missing from the output without any error.**
It was skipped because its dependency or checkpoint is missing. For a job with half a million
campaigns this is intentional, and it's the reason `--preflight` exists. Run it before
anything long:

```bash
python -m mldex.run.campaign --grid <grid> --preflight
```

**Workers get OOM-killed.**
This is nearly always the feature-matrix cache. The largest matrix is about 19 GB and each
worker keeps several in memory. Lower the cache size before you reduce parallelism:

```bash
MLDEX_MATRIX_CACHE_MAX=2 python -m mldex.run.campaign ...
```

Sub-sharding makes this worse, because sub-shards lose the `(library, representation)`
grouping that lets a small cache work well. Use an even lower value for sub-shards.

**The runner exits with code 75.**
That's not an error. It means `--time-budget-s` ran out before the grid was finished. Run the
same command again to resume: a campaign's `run_id` is its configuration, so the runner
skips everything already in the output CSV. On a batch scheduler, treat 75 as "requeue" and
any other non-zero code as a real failure.

**One campaign takes much longer than the others.**
Cost depends mainly on library size times representation width, so GB1pairs or HIS7 with a
language model really is orders of magnitude slower than GCN4 with one-hot. Use
`MLDEX_RUN_TIMEOUT_S` to give up on a single campaign, and split shards by expected work
rather than by number of scenarios.

**The last part of a sweep takes much longer than the average suggested.**
That's expected. The runs that finish last are the expensive ones, so any estimate based on
the runs that finished first is too low. Estimate the remaining time from the worst-case
runs, not from the average of what has finished.

## Analysis

**`ModuleNotFoundError: No module named 'mldex_estimators'`**
`tools/mldex_final_tables.py` imports it from its own folder. Run it from the repository
root, or use `scripts/05_analysis.sh`.

**The audit doesn't agree with a number in the paper.**
Please take this seriously; it's what the audit is for. It has happened before: the audit
pooled the random arm and used marginal means, while the reported number used matched cells.
In that situation one of the two is wrong, and it isn't always the reported one.

## Still stuck?

Please open an issue at <https://github.com/Zadak-H/mldex/issues> and include the command,
the full traceback, your Python and package versions, and which of the two options in
[09 Reproducing the results](09-reproducing-the-results.md) you were following.
