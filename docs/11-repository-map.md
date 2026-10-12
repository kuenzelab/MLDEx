# 11 — Repository map

```
mldex/
├── README.md            short tutorial; this directory is the reference
├── CITATION.cff         how to cite the software and the paper
├── LICENSE              MIT, for the code
├── LICENSE-DATA         CC BY 4.0, for the deposited data
├── Makefile             the same targets as scripts/, for people who type make
├── pyproject.toml       package metadata; the package is `mldex`
├── environment.yml      the sweep + analysis environment
├── environment-esmc.yml ESM-C feature generation only
│
├── scripts/             numbered drivers — the user-facing surface
├── src/mldex/           the package: the simulation and the campaign runner
├── tools/               the analysis programs the scripts call
├── config/              every file that defines the design
├── tests/               smoke tests; no data, no network, no plotting stack
├── docs/                this directory
└── data/                pointer only; nothing tracked
```

This repository is the **software and the analysis**. It does not carry the figure code, the
manuscript tooling or the cluster submission scripts: none of them is needed to run a
campaign or to compute a result, and each of them is specific to one paper or one site.

## scripts/

Thin, numbered, and each one fails loudly. Run them in order the first time.

| | |
|---|---|
| `00_install.sh` | create the environment, install the package, run the tests |
| `01_get_data.sh` | download and verify ProteinGym 1.3, prepare the 16 libraries |
| `02_demo.sh` | eight campaigns on one library, end to end |
| `03_run_campaign.sh` | a campaign grid, locally or as one shard |
| `04_reduce.sh` | cycle logs → one row per campaign |
| `05_analysis.sh` | that parquet → every analysis result |
| `06_build_archive.sh` | assemble and checksum the Zenodo deposit |

There is no figure stage. Nothing in `scripts/` or in the analysis imports matplotlib, and
no result depends on a plot.

## src/mldex/

| module | what it is |
|---|---|
| `simulation/` | the campaign engine |
| `simulation/mlde.py` | the MLDE loop itself, over a cached feature matrix |
| `simulation/runner.py` | the parallel, resume-safe grid runner |
| `simulation/embeddings.py`, `extras.py`, `otf/` | the representation registry |
| `simulation/*_features.py` | one module per structure-aware representation |
| `simulation/regressors.py`, `hpo.py` | the regressor registry and its Optuna search spaces |
| `simulation/acquisition.py` | greedy, expected improvement, random |
| `simulation/pooling.py` | the `site:` and `delta:` transforms |
| `simulation/data.py` | library loading, normalisation, the feature cache |
| `simulation/cost_model.py` | per-scenario cost prediction, for scheduling |
| `landscape/` | landscape covariates and the decorrelating library selector |
| `run/` | the campaign runner, the preflight check and the feature encoders |
| `run/campaign.py` | the entry point: `python -m mldex.run.campaign` |
| `run/preflight.py` | which representations and regressors this environment can run |
| `run/encode_esmc.py`, `esmc_layer_sweep.py` | ESM-C features and its read-out layer |

## tools/

| script | what it does |
|---|---|
| `prepare_libraries.py` | ProteinGym download → the 16 named libraries, verified |
| `build_campaign_grid.py` | the config files → a grid JSON |
| `estimate_campaign.py` | what a grid will cost before you run it |
| `mldex_reduce.py` | cycle logs → one row per campaign |
| `mldex_estimators.py` | the estimators every table is built from, and a descriptive pass |
| `mldex_final_tables.py` | the headline tables |
| `mldex_extra_tables.py` | per-library detail behind each figure |
| `mldex_positive_results.py` | guidance premium, selection rules, recovery |
| `mldex_config_guide.py` | the configuration guide, per budget |
| `mldex_group_transfer.py` | the transfer gap under stricter grouping |
| `mldex_patience.py` | the patience-free arm |
| `mldex_zeroshot_baseline.py` | the label-free comparator |
| `mldex_revision_numbers.py` | quantities added in revision |
| `mldex_audit.py` | every headline number recomputed independently |
| `mldex_inject_numbers.py` | derived CSVs → LaTeX macros |
| `mldex_final_figures.py` | the main and supplementary figures |
| `mldex_patience_figure.py`, `mldex_group_figure.py`, `mldex_full_matrix_figure.py` | the rest |
| `export_figures.py` | both formats into one directory, under the paper's numbering |
| `stamp_headers.py` | re-stamp the canonical header onto every script |

## Conventions

- **The package is `mldex`, the project is MLDEx**, everywhere. Earlier working names were
  retired and nothing carries them.
- **Every script opens with the same header**: what it does, the project, how to cite it, the
  licence. Nothing else. `python tools/stamp_headers.py --check` reports any that drifted;
  `--write` fixes them.
- **Rationale lives in docstrings, not in inline comments.** An earlier pass lifted every
  comment that recorded a statistical or methodological decision into the enclosing
  docstring, and verified by AST comparison that nothing else changed. Keep it that way:
  a comment that says *why* belongs in the docstring, where it is reachable by `help()`.
- **Nothing large is tracked in git.** No CSV, parquet, npy, PDF or log.
- **No plotting anywhere.** Neither the package, the scripts nor the analysis tools import
  matplotlib, and the test suite runs without it.
