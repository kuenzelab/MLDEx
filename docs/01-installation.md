# 01 Installation

## Requirements

- Linux or macOS with Python 3.11 or newer. The package will not import on 3.9 or 3.10.
- conda or mamba. Wherever this page says `conda env create`, `mamba env create` works too.
- About 8 GB of RAM for the quickstart. A full campaign needs a lot more; see
  [06 Running campaigns](06-running-campaigns.md).
- A GPU, but only if you want to generate language-model or structure-based features.
  Anything that reads a cached feature matrix runs on CPU, and so does the whole analysis.

## Quick install

```bash
git clone https://github.com/Zadak-H/mldex.git
cd mldex
bash scripts/00_install.sh      # creates the env, installs the package, runs the tests
conda activate mldex
```

`scripts/00_install.sh` leaves an existing environment alone, so you can safely run it again
after a `git pull`.

## Installing by hand

```bash
conda env create -f environment.yml
conda activate mldex
pip install -e .
pytest -q
```

Use the editable install (`-e`). The analysis scripts are run from the repository, not from
an installed wheel.

## Why there are two environments

| Environment | File | Used for |
|---|---|---|
| `mldex` | `environment.yml` | running campaigns, the analysis, and 27 of the 28 representations |
| `mldex-esmc` | `environment-esmc.yml` | generating ESM-C features, nothing else |

We would have preferred a single environment, but ESM-C's dependencies are ABI-incompatible
with the main one. They can't be solved together, and forcing it gives an environment where
neither works. So ESM-C is only used to write a feature cache. The campaigns then read that
cache from the main environment and never import ESM-C.

```bash
conda env create -f environment-esmc.yml      # only needed to regenerate ESM-C features
```

If you are reproducing the published analysis and not regenerating features, you can skip
this environment.

## Checking the install

```bash
pytest -q
```

The smoke tests need no cluster and no data. Among other things they check that a campaign
is fully determined by `(config, seed)`. The whole benchmark relies on this, and the earlier
version of the code did not guarantee it.

## Optional: extra feature generators

Some representations need a model checkpoint or an external tool that pip can't install.
These are optional. If one is missing, the campaign skips that representation instead of
crashing. `--preflight` lists exactly which representations your environment can build:

```bash
python -m mldex.run.campaign --grid config/campaign_mldex16_nongp.json --preflight
```

Please run this before any long job. Otherwise a campaign can finish with fewer
representations than the grid contains, and you only notice when the analysis has gaps.
