# scripts/

These are the scripts you'll normally run. Each one sets `PYTHONPATH`, checks that its
inputs exist, stops with an error if something is wrong, and then calls the actual code in
`tools/` or `src/mldex/`. Everything they do can also be run by hand.

The first time, run them in order:

| Script | What it does | Notes |
|---|---|---|
| `00_install.sh` | creates the environment, installs the package, runs the smoke tests | safe to run again |
| `01_get_data.sh` | downloads ProteinGym 1.3 and prepares and checks the 16 libraries | about 1.2 GB |
| `02_demo.sh` | eight campaigns on YAP1 | a few minutes |
| `03_run_campaign.sh` | runs a campaign grid, either all of it or one shard | asks before it starts |
| `04_reduce.sh` | turns the per-cycle logs into one row per campaign | |
| `05_analysis.sh` | computes all analysis results into `results/derived/final` | |

There are no plotting or cluster scripts. `03_run_campaign.sh` handles sharding and
resuming itself, so you use the same command on a single machine and on a cluster. See
[docs/06-running-campaigns.md](../docs/06-running-campaigns.md).

The same steps are also available as make targets, e.g. `make demo`, `make analysis` or
`make reproduce`.

## Environment variables

| Variable | Effect |
|---|---|
| `MLDEX_DATA_DIR`, `MLDEX_PDB_DIR` | location of the libraries and structures |
| `MLDEX_JOBS` | number of parallel jobs |
| `MLDEX_CYCLES` | maximum number of cycles |
| `MLDEX_RUNS`, `MLDEX_FINAL`, `MLDEX_PATIENCE` | input and output paths for the analysis |
| `MLDEX_YES=1` | skip the confirmation prompts (useful for batch jobs) |
| `MLDEX_RESCORE_ZEROSHOT=1` | recompute the zero-shot comparator instead of using the archived one |

All options are described in [docs/05-configuration.md](../docs/05-configuration.md).
