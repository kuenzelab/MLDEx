# 06 Running campaigns

## Cost

The published campaign has 516,096 designed scenarios and took about 650,000 CPU hours,
roughly 1.7 CPU hours per campaign. This is not something to run on a laptop. Most people
will want [09 Reproducing the results](09-reproducing-the-results.md) instead, which starts
from the archived run log and doesn't run any campaigns.

If you do want to run campaigns, estimate the cost first:

```bash
python tools/estimate_campaign.py
python -m mldex.run.campaign --grid config/campaign_mldex16_nongp.json --estimate
```

Cost depends mostly on library size times representation width, much less on the regressor.
GB1pairs (536,962 variants) with a language model costs about a thousand times more than
GCN4 (2,638) with one-hot. A grid that is balanced in number of scenarios can therefore be
very unbalanced in run time, and in our experience this is the biggest practical problem
when running the benchmark.

## Running

```bash
bash scripts/03_run_campaign.sh                                    # the published grid
bash scripts/03_run_campaign.sh config/campaign_demo.json out.csv  # a small grid
```

The script runs the preflight check, prints a cost estimate and asks for confirmation before
it starts. In a batch job, set `MLDEX_YES=1` to skip the prompt.

Under the hood it is a single command:

```bash
python -m mldex.run.campaign \
    --grid config/campaign_mldex16_nongp.json \
    --out results/campaign/mldex_master.csv \
    --n-jobs -1 --n-cycles 40
```

| Flag | Effect |
|---|---|
| `--preflight` | list which representations and regressors this environment can run |
| `--estimate` | number of scenarios and expected cost, without running anything |
| `--encode-only` | build the feature cache and stop |
| `--no-precompute` | use the existing cache without checking it |
| `--shard i/K` | run shard *i* of *K* into its own CSV |
| `--time-budget-s N` | stop cleanly after N seconds and exit with code 75 |
| `--merge` | combine the shard CSVs into one file |
| `--summarize` | marginal success rates from a finished CSV |

## Always run the preflight

If a representation's dependency or checkpoint is missing, it is skipped rather than
treated as an error. For a job with 500,000 campaigns that is what you want, since one
missing checkpoint shouldn't cost you a week. But it also means that a campaign started
without a preflight can end up with fewer representations than the grid, and you won't
notice until the analysis has gaps.

```bash
python -m mldex.run.campaign --grid config/campaign_mldex16_nongp.json --preflight
```

## Encoding is a separate step

Campaigns don't compute features inside the loop. Each `(library, representation)` pair is
encoded once into `cache/<LIBRARY>__<representation>.X.npy`, which every campaign that
needs it memory-maps. The 448 pairs together are about 694 GB, so the cache is built in its
own step, which can be sharded and runs on the GPU:

```bash
python -m mldex.run.campaign --grid <grid> --encode-only --shard 0/8
```

ESM-C features are encoded in their own environment, since its dependencies can't be
installed alongside the main ones (see [01 Installation](01-installation.md)). Its read-out
layer is chosen per library based on held-out Spearman correlation before any campaign is
run. Choosing it based on campaign outcomes would introduce a selection effect. The chosen
layers are stored in `config/esmc_layers.json`.

## Resuming and running in parallel

Resuming needs nothing except the output CSV. Since a campaign's `run_id` is its
configuration, the runner reads the CSV at start-up, skips the scenarios already in it and
runs the rest. If you interrupt it, run the same command again and it carries on. Results
are written every `--chunk-size` scenarios (64 by default), so if the job is killed you
lose at most that many.

Parallelism works the same way. `--shard i/K` splits the grid into K parts, each writing its
own CSV. With `--time-budget-s`, a shard stops cleanly before its time limit and exits with
code 75, which means "not finished, please run again". Any scheduler that resubmits jobs on
exit code 75 and treats other non-zero codes as failures can run the whole campaign:

```bash
MLDEX_SHARD=3/80 MLDEX_TIME_BUDGET_S=72000 bash scripts/03_run_campaign.sh
```

At the end, `--merge` combines the shard CSVs.

**Split shards by work, not by number of scenarios.** Splitting the scenarios evenly gives
very uneven run times, because cost depends on library size times representation width.
Sort the grid by predicted cost (`mldex.simulation.cost_model` does the prediction) and
hand out the expensive scenarios first. Otherwise some shards finish in an hour and others
take a week.

We don't include any job submission scripts. The ones used for the published campaign were
written for two specific clusters, with their own partitions and accounts, and wouldn't be
useful elsewhere.

## Memory

Each worker uses a single BLAS/OpenMP thread, so *N* workers fit on *N* cores. What usually
kills jobs is the feature-matrix cache: each worker keeps recently used matrices in memory,
and the largest ones (GB1pairs with a language model) are about 19 GB each. Workers are
scheduled grouped by `(library, representation)`, so even a small cache almost always hits:

```bash
MLDEX_MATRIX_CACHE_MAX=2 python -m mldex.run.campaign ...
```

If workers are being OOM-killed, lower this first. Reducing `--n-jobs` also works but
costs more throughput.

Predictions over the unlabelled variants read the memory-mapped matrix block by block. Fancy
indexing would make a full copy in RAM for every worker.

## Output

The output is one long CSV with one row per cycle per campaign. Each row also contains the
campaign's settings and final outcome, so trajectories and end results both come from the
same file. That's why the full data set is a single table rather than a folder of per-run
files.

## Lessons from the published campaign

Some things we learned the hard way:

- **Always run the preflight.** A missing checkpoint quietly shrinks the design.
- **Run a pilot shard before using the full allocation.** This caught two bugs in our
  campaign: a `--shard` argument that was parsed but never passed on, so every worker ran
  the whole grid, and a memmap that was fancy-indexed into a 19 GB copy in RAM for each
  worker. Both would have been far more expensive at full scale.
- **Estimate the end of the run from the worst-case runs.** The last runs to finish are
  the expensive ones, so a budget based on the runs that finished first will always be too
  small.

Next: [07 Analysis](07-analysis.md) explains how these logs are turned into one row per
campaign.
