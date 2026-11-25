# 11 Repository map

```
mldex/
├── README.md            short introduction; docs/ has the details
├── CITATION.cff         how to cite the software and the paper
├── LICENSE              MIT, for the code
├── LICENSE-DATA         CC BY 4.0, for the deposited data
├── Makefile             the same steps as scripts/, as make targets
├── pyproject.toml       package metadata; the package is called `mldex`
├── environment.yml      environment for campaigns and analysis
├── environment-esmc.yml environment for ESM-C feature generation only
│
├── scripts/             numbered scripts you run directly
├── src/mldex/           the package: simulation and campaign runner
├── tools/               the analysis programs called by the scripts
├── config/              all files that define the design
├── tests/               smoke tests; no data, no network, no plotting libraries
├── docs/                this documentation
└── data/                only a README; the data are not tracked
```

This repository contains the software and the analysis. Figure code, manuscript files and
cluster submission scripts are not included. None of them is needed to run a campaign or
compute a result, and each was specific to the paper or to one computing site.

## scripts/

Short numbered scripts that stop with a clear error when something is wrong. Run them in
order the first time.

| Script | What it does |
|---|---|
| `00_install.sh` | creates the environment, installs the package, runs the tests |
| `01_get_data.sh` | downloads and checks ProteinGym 1.3, prepares the 16 libraries |
| `02_demo.sh` | eight campaigns on one library, from start to finish |
| `03_run_campaign.sh` | runs a campaign grid, either all of it or one shard |
| `04_reduce.sh` | turns cycle logs into one row per campaign |
| `05_analysis.sh` | computes all analysis results from that table |

There is no plotting step. Nothing in `scripts/` or in the analysis imports matplotlib, and
no result depends on a plot.

## src/mldex/

| Module | Contents |
|---|---|
| `simulation/` | the campaign engine |
| `simulation/mlde.py` | the MLDE loop, running over a cached feature matrix |
| `simulation/runner.py` | parallel grid runner that can resume |
| `simulation/embeddings.py`, `extras.py`, `otf/` | the representations |
| `simulation/*_features.py` | one module per structure-aware representation |
| `simulation/regressors.py`, `hpo.py` | the regressors and their Optuna search spaces |
| `simulation/acquisition.py` | greedy, expected improvement, random |
| `simulation/pooling.py` | the `site:` and `delta:` transformations |
| `simulation/data.py` | loading libraries, normalisation, the feature cache |
| `simulation/cost_model.py` | cost prediction per scenario, used for scheduling |
| `landscape/` | landscape covariates and the library selection |
| `run/` | campaign runner, preflight check and feature encoders |
| `run/campaign.py` | the entry point: `python -m mldex.run.campaign` |
| `run/preflight.py` | checks which representations and regressors the environment can run |
| `run/encode_esmc.py`, `esmc_layer_sweep.py` | ESM-C features and the choice of read-out layer |

## tools/

| Program | What it does |
|---|---|
| `prepare_libraries.py` | ProteinGym download → the 16 libraries, checked |
| `build_campaign_grid.py` | config files → grid JSON |
| `estimate_campaign.py` | estimated cost of a grid before you run it |
| `mldex_reduce.py` | cycle logs → one row per campaign |
| `mldex_estimators.py` | the estimators all tables are built from, plus a descriptive summary |
| `mldex_final_tables.py` | the main tables |
| `mldex_extra_tables.py` | per-library details |
| `mldex_positive_results.py` | guidance premium, selection rules, recovery |
| `mldex_config_guide.py` | the configuration guide, per budget |
| `mldex_group_transfer.py` | the transfer gap with stricter grouping |
| `mldex_full_matrix_table.py` | success for every combination on every library |
| `mldex_patience.py` | the patience-free arm |
| `mldex_zeroshot_baseline.py` | the zero-shot comparator |
| `mldex_comparators.py` | comparators for the guidance premium, and bounds on selection |
| `mldex_audit.py` | independent recomputation of the main numbers |

## Conventions

- The package is called `mldex` and the project MLDEx, everywhere. Earlier working names are
  no longer used.
- Every script starts with the same header: what it does, the project, how to cite it and
  the licence. There are no other comments; explanations go in docstrings, where `help()`
  can find them.
- Large files are not tracked in git: no CSV, parquet, npy, PDF or log files.
- No plotting. Neither the package, the scripts nor the analysis programs import
  matplotlib, and the tests run without it.
