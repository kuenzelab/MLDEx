# MLDEx

MLDEx is a benchmark for machine-learning-guided directed evolution (MLDE). Most MLDE
benchmarks ask how well a model predicts held-out variants. We wanted to know something
slightly different: if you actually run a directed-evolution campaign with a given setup,
does it find a good variant, and how many assays does that cost?

To answer that, we simulated complete campaigns on 16 deep mutational scanning landscapes
and crossed four design choices in a balanced factorial:

- how variants are represented (28 options)
- which regression model is trained (9)
- how the next batch is chosen, i.e. the acquisition strategy (3)
- how many variants go into each batch (4)

Since everything is crossed in one design, we can compare experimental choices (batch size,
acquisition) with modelling choices (representation, regressor) on equal terms. Each
campaign is one simulated experiment that runs until it reaches the target, stops improving,
or hits 40 cycles. The released data contain 557,143 campaigns.

This is the main way MLDEx differs from ProteinGym and FLIP. Those benchmarks score
predictions on held-out variants, and a setup that predicts well there can still fail to
find an improved variant in a campaign.

![Overview of MLDEx. The 16 protein landscapes and the four configuration factors feed into
a simulated MLDE campaign (train model, select next batch, measure fitness, repeat). The two
panels on the right are schematics of what ML guidance buys over random screening and of how
configuration effects vary between landscapes.](docs/mldex-cover.png)

## Installation

```bash
git clone https://github.com/Zadak-H/mldex.git
cd mldex
bash scripts/00_install.sh      # creates the conda env, installs the package, runs the smoke tests
conda activate mldex
```

You need Python 3.11 or newer. ESM-C features are generated in a second conda environment,
which most users won't need. See [docs/01-installation.md](docs/01-installation.md) for
the details.

## Quick demo

```bash
bash scripts/01_get_data.sh     # downloads ProteinGym 1.3, checks it, prepares the 16 libraries
bash scripts/02_demo.sh         # runs eight small campaigns on YAP1
```

The output should end roughly like this:

```
[campaign] 8 scenarios, 8 remaining (0 done)
[encode] YAP1/one_hot: 10075 variants (|seq|=504) ...
[campaign] COMPLETE

=== success ratio by acquisition ===
greedy    1.0
random    0.0
```

The demo uses one library, two representations, two regressors and two acquisition
strategies, so it runs the whole pipeline in a few minutes on a laptop. It is a check that
your installation works, not a result. More in [docs/02-quickstart.md](docs/02-quickstart.md).

## Reproducing the results

All results in the paper can be recomputed from the archived run log. You don't need a
cluster or a GPU for this. Download the log from Zenodo, unpack it into
`results/analysis_input/` and run:

```bash
make reproduce
```

When we tested this, 90 of the 91 analysis outputs came out byte-identical. The remaining one
differs in the 16th significant digit of a single confidence bound. See
[docs/09-reproducing-the-results.md](docs/09-reproducing-the-results.md).

If you'd rather run your own campaigns, start with
[docs/06-running-campaigns.md](docs/06-running-campaigns.md), and please read the part on
compute cost first. The published campaign took about 650,000 CPU hours. The runner splits
the work into shards and picks up where it left off, so the same command works on a single
machine and under a job scheduler.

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

Each target simply calls the corresponding script in `scripts/`.

This repository holds the code for running campaigns and for the analysis. Plotting code,
manuscript files and cluster submission scripts are not included, since neither part
depends on them.

## Main findings

- **ML guidance helps, but less than often assumed.** If the initial training set is
  counted as part of the budget, guided campaigns succeed 2.2 times as often as random
  screening when starting from 100 variants, and only 1.1 times as often when starting
  from 1,000.
- **A zero-shot ranking does about as well as guided campaigns** at the same total budget,
  and better at small budgets. We read this mainly as a problem with starting from a
  uniformly random initial set, not as an argument against MLDE.
- **The best configuration does not carry over to a new landscape.** Choosing the best
  setup on 15 landscapes and applying it to the 16th loses 12.1 percentage points, and none
  of the selection rules we tried fixes this.
- **Rules about the budget do carry over.** Small batches are better early and large
  batches are better later, on every landscape, with the switch at around 220 acquired
  assays.
- Among the top configurations, success rates differ by only 1.3 percentage points, but
  compute cost differs 180-fold.

The numbers behind each of these, and which file they come from, are in
[docs/10-results.md](docs/10-results.md).

## Documentation

The full documentation is in [docs/](docs/), starting from [docs/README.md](docs/README.md).
It covers installation, data, benchmark design, configuration, running campaigns, analysis,
statistics, reproduction, results, a map of the repository and troubleshooting, as well as
the pre-registration and how the libraries were selected.

## Data availability

Large files are not kept in git. The libraries come from
[ProteinGym 1.3](https://doi.org/10.5281/zenodo.15293562). The campaign log (557,143
campaigns, one row each) and all derived tables are on Zenodo under
`10.5281/zenodo.23320790`, licensed CC BY 4.0. See [docs/03-data.md](docs/03-data.md).

## Citation

```bibtex
@article{sinharoy2026mldex,
  title   = {Evaluating the Generalizability of Machine-Learning-Guided Directed
             Evolution Across Protein Fitness Landscapes},
  author  = {SinhaRoy, Rajarshi and Tauber, Alexander and K{\"u}nze, Georg},
  year    = {2026}
}
```

Citation metadata is also in [CITATION.cff](CITATION.cff). If you use the campaign data
rather than the code, please cite both the paper and the Zenodo deposit.

## Licence

The code is under the [MIT licence](LICENSE) and the deposited data under
[CC BY 4.0](LICENSE-DATA). The ProteinGym libraries and structures are redistributed under
their original terms.
