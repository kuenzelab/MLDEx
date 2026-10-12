# 01 — Installation

## Requirements

- Linux or macOS, Python 3.11 or newer (3.9 and 3.10 will not import the package).
- conda or mamba. `mamba env create` is a drop-in replacement everywhere below.
- ~8 GB RAM for the quickstart. A full campaign wants far more; see
  [06 — Running campaigns](06-running-campaigns.md).
- A GPU only for generating language-model and structure-based features. Everything that
  reads a cached feature matrix is CPU-only, and so is the entire analysis.

## The short version

```bash
git clone https://github.com/Zadak-H/mldex.git
cd mldex
bash scripts/00_install.sh      # creates the env, installs the package, runs the tests
conda activate mldex
```

`scripts/00_install.sh` is idempotent: it leaves an existing environment alone, so it is
safe to re-run after a `git pull`.

## Doing it by hand

```bash
conda env create -f environment.yml
conda activate mldex
pip install -e .
pytest -q
```

`pip install -e .` installs in editable mode, which is what you want: the analysis scripts
are run from the repository, not from a wheel.

## Why there are two environments

| environment | file | what it is for |
|---|---|---|
| `mldex` | `environment.yml` | the campaign sweep, the analysis, and 27 of the 28 representations |
| `mldex-esmc` | `environment-esmc.yml` | ESM-C feature generation, and nothing else |

ESM-C's dependencies are ABI-incompatible with the sweep environment — they cannot be
resolved into one environment, and forcing it produces an environment in which neither works.
The split is therefore a constraint, not a preference. ESM-C is used to **write a feature
cache**; the campaign then reads that cache in the main environment and never imports ESM-C.

```bash
conda env create -f environment-esmc.yml      # only if you need to regenerate ESM-C features
```

If you are reproducing the published analysis rather than regenerating features, you do not
need this environment at all.

## Verifying the install

```bash
pytest -q
```

The smoke tests run without a cluster and without any data. They assert, among other things,
that a campaign is a deterministic function of `(config, seed)` — which is the property the
whole benchmark rests on, and the one that the predecessor codebase did not have.

## Optional: feature-generation extras

Several representations need a model checkpoint or an external tool that is not a Python
dependency. They are optional: a campaign skips a representation whose backing is missing
rather than failing, and `--preflight` reports exactly which ones this environment can run.

```bash
python -m mldex.run.campaign --grid config/campaign_mldex16_nongp.json --preflight
```

Run that before any long job. A campaign started without it quietly returns a smaller design
than the grid describes, and you will not find out until the analysis has holes in it.
