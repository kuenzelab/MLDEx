# Setup

## Requirements

- Linux or macOS with Python 3.11 or newer.
- conda or mamba (`mamba env create` works wherever this page says `conda env create`).
- About 8 GB of RAM for the demo.
- A GPU only if you want to generate language-model or structure-based features. Everything
  else, including the whole analysis, runs on CPU.

## Installation

```bash
git clone https://github.com/Zadak-H/mldex.git
cd mldex
bash scripts/00_install.sh      # creates the env, installs the package, runs the tests
conda activate mldex
```

Or by hand:

```bash
conda env create -f environment.yml
conda activate mldex
pip install -e .
pytest -q
```

There is a second environment, `environment-esmc.yml`, which is only needed to generate
ESM-C features. Its dependencies can't be installed together with the main ones. If you are
only reproducing the analysis, you don't need it.

```bash
conda env create -f environment-esmc.yml
```

## Data

```bash
bash scripts/01_get_data.sh
```

This downloads ProteinGym 1.3 from Zenodo record
[15293562](https://doi.org/10.5281/zenodo.15293562) (about 1.2 GB), checks the MD5 sums,
and extracts the 16 libraries listed in `config/libraries.yaml`. If a library's variant
count doesn't match the expected value, the script stops, since the library set was chosen
from release 1.3.

| File | MD5 |
|---|---|
| `DMS_ProteinGym_substitutions.zip` | `ca1a4d46941ef33cc972245347118c7d` |
| `DMS_substitutions.csv` | `c434631737013fceb56efc98056151e0` |
| `ProteinGym_AF2_structures.zip` | `442881616899de02cd1c1b0a57badd37` |

```
data/
├── libraries/     <NAME>.csv   the ProteinGym assay CSV, unchanged
├── structures/    <NAME>.pdb   AlphaFold2 models, only needed by structure-based representations
└── raw/           the original download
```

Set `MLDEX_DATA_DIR` and `MLDEX_PDB_DIR` to keep the libraries and structures somewhere
else.

## Demo

```bash
bash scripts/02_demo.sh
```

Eight campaigns on YAP1 (`config/campaign_demo.json`), which take a few minutes. The output
goes to `results/demo/demo.csv`, one row per cycle per campaign. `MLDEX_JOBS` and
`MLDEX_CYCLES` change the number of parallel jobs and the cycle cap.

## Common problems

**`TypeError: unsupported operand type(s) for |: 'type' and 'NoneType'`** means you are on
Python 3.9 or 3.10, probably in the `base` environment instead of `mldex`.

**`ModuleNotFoundError: No module named 'mldex'`** means `pip install -e .` wasn't run, or
you are running something from `tools/` without `PYTHONPATH=src`. The scripts in `scripts/`
set this for you.

**The environment won't solve.** Try `mamba env create`. If it still fails, check whether
strict channel priority is clashing with a pinned CUDA build.

**`wrong ProteinGym release?`** The download is not release 1.3. Use the pinned Zenodo
record above, not the "latest" link.
