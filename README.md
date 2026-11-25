# MLDEx

MLDEx is a benchmark for machine-learning-guided directed evolution (MLDE). Instead of
scoring how well a model predicts held-out variants, it simulates complete directed-evolution
campaigns and checks whether they find a top variant, and at what cost.

We crossed four choices (variant representation, regression model, acquisition strategy and
batch size) across 16 deep mutational scanning landscapes from ProteinGym, giving 557,143
simulated campaigns. The design and the results are described in the paper; this repository
contains the code to run the campaigns and reproduce the analysis.

![Overview of MLDEx. The 16 protein landscapes and the four configuration factors feed into
a simulated MLDE campaign (train model, select next batch, measure fitness, repeat). The two
panels on the right are schematics of what ML guidance buys over random screening and of how
configuration effects vary between landscapes.](docs/mldex-cover.png)

## Installation

```bash
git clone https://github.com/Zadak-H/mldex.git
cd mldex
bash scripts/00_install.sh      # creates the conda env, installs the package, runs the tests
conda activate mldex
```

Requires Python 3.11 or newer. More in [docs/setup.md](docs/setup.md).

## Quick demo

```bash
bash scripts/01_get_data.sh     # downloads ProteinGym 1.3 and prepares the 16 libraries
bash scripts/02_demo.sh         # runs eight small campaigns on YAP1
```

This runs the whole pipeline on one library in a few minutes. It is only a check that
everything works.

## Reproducing the results

Download the run log from Zenodo (`10.5281/zenodo.23320790`), unpack it into
`results/analysis_input/`, and run:

```bash
make reproduce
```

No cluster or GPU is needed. See [docs/reproduce.md](docs/reproduce.md). To run new
campaigns, see [docs/campaigns.md](docs/campaigns.md); the full published campaign took
about 650,000 CPU hours.

## Make targets

| Target | What it does |
|---|---|
| `make install` | set up the environment, install the package, run the tests |
| `make data` | download and prepare the libraries |
| `make demo` | run the eight-campaign demo |
| `make reduce` | turn the per-cycle logs into one row per campaign |
| `make analysis` | compute all analysis results into `results/derived/final` |
| `make reproduce` | `reduce` followed by `analysis` |
| `make test` | run the smoke tests |

## Data availability

The libraries come from [ProteinGym 1.3](https://doi.org/10.5281/zenodo.15293562). The
campaign log and all derived tables are on Zenodo under `10.5281/zenodo.23320790` (CC BY
4.0).

## Citation

```bibtex
@article{sinharoy2026mldex,
  title   = {Evaluating the Generalizability of Machine-Learning-Guided Directed
             Evolution Across Protein Fitness Landscapes},
  author  = {SinhaRoy, Rajarshi and Tauber, Alexander and K{\"u}nze, Georg},
  year    = {2026}
}
```

See also [CITATION.cff](CITATION.cff). If you use the campaign data, please cite both the
paper and the Zenodo deposit.

## Licence

Code: [MIT](LICENSE). Deposited data: [CC BY 4.0](LICENSE-DATA). The ProteinGym libraries
and structures keep their original terms.
