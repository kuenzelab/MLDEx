# Running campaigns

The published campaign took about 650,000 CPU hours. If you only want to recompute the
results, see [reproduce.md](reproduce.md) instead; that needs no campaigns at all.

## Configuration

The design is defined by four files in `config/`: `factors.yaml`, `libraries.yaml`,
`representations.yaml` and `regressors.yaml`. A grid is generated from them:

```bash
python tools/build_campaign_grid.py --out config/campaign_mldex16.json
```

`campaign_mldex16_nongp.json` is the grid that was actually run (without
`gaussian_process`), `campaign_demo.json` is the demo, and `campaign_patience_g*.json` are
the patience-free runs. Each campaign's `run_id` is its configuration joined with pipes, for
example `YAP1|georgiev|rf|n100|g50|greedy|s42|d999.0|uniform|h5`.

To add a library, representation, regressor or acquisition function, add it to the
corresponding YAML file (and, for the last three, to `embeddings.py`, `regressors.py` +
`hpo.py`, or `acquisition.py` in `src/mldex/simulation/`), then regenerate the grid.
`python tools/estimate_campaign.py` tells you what the new grid will cost.

## Running

```bash
bash scripts/03_run_campaign.sh                                    # the published grid
bash scripts/03_run_campaign.sh config/campaign_demo.json out.csv  # a small grid
```

The script runs a preflight check, prints a cost estimate and asks before starting
(`MLDEX_YES=1` skips the prompt). Underneath it calls:

```bash
python -m mldex.run.campaign --grid <grid> --out <csv> --n-jobs -1 --n-cycles 40
```

| Flag | Effect |
|---|---|
| `--preflight` | list which representations and regressors this environment can run |
| `--estimate` | number of scenarios and expected cost, without running anything |
| `--encode-only` | build the feature cache and stop |
| `--shard i/K` | run shard *i* of *K* into its own CSV |
| `--time-budget-s N` | stop cleanly after N seconds and exit with code 75 |
| `--merge` | combine the shard CSVs |
| `--summarize` | success rates from a finished CSV |

**Run `--preflight` before any long job.** A representation whose checkpoint or dependency
is missing is skipped without an error, so otherwise you may only notice the gap during the
analysis.

## Features

Each `(library, representation)` pair is encoded once into
`cache/<LIBRARY>__<representation>.X.npy`. All 448 pairs take about 694 GB, so this is a
separate step, usually on a GPU:

```bash
python -m mldex.run.campaign --grid <grid> --encode-only --shard 0/8
```

ESM-C features are encoded in the `mldex-esmc` environment. The read-out layer per library
is stored in `config/esmc_layers.json`.

## Resuming and clusters

The runner skips every `run_id` already in the output CSV, so re-running the same command
resumes an interrupted job. With `--shard` and `--time-budget-s` it works under any batch
scheduler: exit code 75 means "not finished, run again", anything else non-zero is a real
failure.

```bash
MLDEX_SHARD=3/80 MLDEX_TIME_BUDGET_S=72000 bash scripts/03_run_campaign.sh
```

Run time depends mainly on library size times representation width. GB1pairs with a
language model is about a thousand times slower than GCN4 with one-hot, so split shards by
predicted cost (`mldex.simulation.cost_model`), not by number of scenarios. Run one pilot
shard before using a large allocation.

## Memory

Each worker uses one thread. Workers that get OOM-killed are almost always caused by the
feature-matrix cache (the largest matrix is about 19 GB). Lower it first:

```bash
MLDEX_MATRIX_CACHE_MAX=2 python -m mldex.run.campaign ...
```

## Environment variables

| Variable | Meaning |
|---|---|
| `MLDEX_DATA_DIR`, `MLDEX_PDB_DIR` | libraries and structures |
| `MLDEX_CACHE_DIR` | feature cache (default `cache/`) |
| `MLDEX_JOBS` | parallel jobs |
| `MLDEX_CYCLES` | cycle cap |
| `MLDEX_SHARD`, `MLDEX_SUBSHARD` | `i/K` shard, and a further `j/M` split |
| `MLDEX_TIME_BUDGET_S` | stop and exit with code 75 when the time is used up |
| `MLDEX_MATRIX_CACHE_MAX` | feature matrices cached per worker |
| `MLDEX_RUN_TIMEOUT_S` | give up on a single campaign that takes longer than this |
| `MLDEX_YES=1` | skip confirmation prompts |
