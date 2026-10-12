# 12 — Troubleshooting

## Install

**`TypeError: unsupported operand type(s) for |: 'type' and 'NoneType'`**
Python 3.9 or 3.10. The package uses PEP 604 unions and needs **3.11 or newer**. You are
almost certainly in `base` rather than in the `mldex` environment.

**`ModuleNotFoundError: No module named 'mldex'`**
Either `pip install -e .` was not run, or you are running a script from `tools/` without
`PYTHONPATH=src`. The `scripts/` drivers set it for you.

**`conda env create` takes forever or fails to solve.** Use `mamba env create` with the same
file. If it still fails, the usual culprit is a channel priority set to `strict` against a
pinned CUDA build.

## Data

**`wrong ProteinGym release?`**
`tools/prepare_libraries.py` checks each library's variant count against
`config/libraries.yaml` and refuses a mismatch. The library set was selected against
**release 1.3**, and a later release renumbers assays. Re-download from the pinned Zenodo
record rather than from the project's latest link. `--allow-count-mismatch` overrides the
check; do not use it for anything you intend to compare against the published corpus.

**`structure <NAME>.pdb not found`**
Only the structure-based representations need it. Everything else runs.

## Campaigns

**A representation is silently missing from the output.**
It was *skipped*, not failed — its dependency or checkpoint is absent. This is deliberate for
a half-million-campaign job, and it is why `--preflight` exists. Run it before anything long:

```bash
python -m mldex.run.campaign --grid <grid> --preflight
```

**Workers are OOM-killed.**
Almost always the feature-matrix cache: the widest matrix is ~19 GB, and each worker holds
several. Lower the bound before lowering parallelism:

```bash
MLDEX_MATRIX_CACHE_MAX=2 python -m mldex.run.campaign ...
```

Sub-sharding makes this worse, because sub-shards lose the `(library, representation)`
grouping that keeps a small cache hitting. Lower the bound further for sub-shards.

**The runner exits 75.**
That is not an error. It means `--time-budget-s` was reached before the grid was finished.
Re-running the same command resumes: a campaign's `run_id` is its configuration, so the
runner drops what is already in the output CSV and continues. Under a batch scheduler, treat
75 as "requeue me" and any other non-zero exit as a real failure.

**A campaign is running far longer than its neighbours.**
Cost is dominated by library size × representation width, so GB1pairs or HIS7 against a
language model is genuinely orders of magnitude slower than GCN4 against one-hot. Use
`MLDEX_RUN_TIMEOUT_S` to abandon a single campaign, and shard by measured work rather than by
scenario count.

**The tail of a sweep takes far longer than the average suggested.**
Expected. The tail is the expensive runs by construction — cost is dominated by library size
× representation width — so any budget extrapolated from the runs that finished first is too
small. Size the tail from the per-run worst case, not from the mean of what completed.

## Analysis

**`ModuleNotFoundError: No module named 'mldex_estimators'`**
`tools/mldex_final_tables.py` imports it from its own directory. Run it from the repository
root, or use `scripts/05_analysis.sh`.

**The audit disagrees with a number in the paper.**
Take it seriously — that is what it is for. When this happened during revision, the cause was
the audit pooling the random arm and using marginal means where the manuscript used matched
cells. One of the two is wrong, and it is not always the paper.

## Still stuck

Open an issue at <https://github.com/Zadak-H/mldex/issues> with the command, the full
traceback, your Python and package versions, and which of the two routes in
[09 — Reproducing the results](09-reproducing-the-results.md) you were following.
