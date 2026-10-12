# MLDEx

A factorial benchmark of **machine-learning-guided directed evolution (MLDE)**, measured in
campaigns rather than predictions.

Four design decisions are crossed in one balanced block across 16 deep mutational scanning
landscapes — how a variant is **represented** (28 levels), which **regressor** is fitted (9),
how the next assay batch is **selected** (3), and how **large** that batch is (4) — so that
the return on an experimental decision is measured against the return on a modelling one
inside a single study. The unit of analysis is a *campaign*: one simulated directed-evolution
experiment, run to success, plateau or a 40-cycle cap. The released corpus holds **557,143**
of them.

That is the difference from ProteinGym and FLIP, which score a model on held-out variants. A
configuration can rank beautifully and still find nothing.

![The MLDEx benchmark: 16 experimental protein landscapes and a crossed configuration space
feed simulated MLDE campaigns; the two panels below show what guidance buys and how much the
effect of a configuration choice depends on the landscape.](docs/mldex-workflow.png)

---

## Install

```bash
git clone https://github.com/Zadak-H/mldex.git
cd mldex
bash scripts/00_install.sh      # conda env, editable install, smoke tests
conda activate mldex
```

Python 3.11+. Details and the second (ESM-C) environment: [docs/01-installation.md](docs/01-installation.md).

## Five-minute tutorial

```bash
bash scripts/01_get_data.sh     # ProteinGym 1.3, checksummed, 16 libraries prepared
bash scripts/02_demo.sh         # eight campaigns on YAP1, end to end
```

```
[campaign] 8 scenarios, 8 remaining (0 done)
[encode] YAP1/one_hot: 10075 variants (|seq|=504) ...
[campaign] COMPLETE

=== success ratio by acquisition ===
greedy    1.0
random    0.0
```

Eight campaigns, one library, two representations, two regressors — the whole pipeline at a
scale you can watch. Nothing in it is a result; see [docs/02-quickstart.md](docs/02-quickstart.md).

## Reproduce the results

Every result is a deterministic function of the archived run log — no cluster, no GPU. Fetch
the log from Zenodo, unpack it into `results/analysis_input/`, then:

```bash
make reproduce
```

Verified: 90 of the 91 analysis results come back byte for byte; the 91st differs in the
sixteenth significant digit of one confidence bound. See [docs/09-reproducing-the-results.md](docs/09-reproducing-the-results.md).

To run a campaign of your own instead, start at
[docs/06-running-campaigns.md](docs/06-running-campaigns.md) — and read the cost section
first: the published campaign took about 650,000 CPU-hours. The runner shards and resumes on
its own, so it works the same on one machine as under a scheduler.

## Commands

| | |
|---|---|
| `make install` | environment, package, tests |
| `make data` | download and prepare the libraries |
| `make demo` | the eight-campaign demo |
| `make reduce` | cycle logs → one row per campaign |
| `make analysis` | → every analysis result in `results/derived/final` |
| `make reproduce` | reduce, then analysis |
| `make test` | smoke tests |

Every target is a one-line wrapper around the matching script in `scripts/`.

This repository is the **software and the analysis**: it runs campaigns and computes results.
It carries no figure code, no manuscript tooling and no cluster submission scripts — none of
them is needed for either, and nothing here imports matplotlib.

## What the benchmark found

- **Guidance helps, modestly and conditionally.** Charged in *total* assays, 2.2× over random
  screening at an initial set of 100, and 1.1× at 1,000.
- **A label-free zero-shot ranking matches guided campaigns** at equal total budget, and beats
  them at small budgets — an indictment of uniform seeding, not of MLDE.
- **Configuration choice does not transfer.** Picking the best configuration on 15 landscapes
  costs 12.1 pp on the 16th, and no selection rule repairs it.
- **Budget-level rules do transfer.** The batch-size effect reverses with the assay budget on
  every landscape, crossing at about 220 acquired assays.
- Among the leading combinations, **cost separates them and success does not**: a 180-fold
  spread in compute across 1.3 pp of success.

With the numbers and their sources: [docs/10-results.md](docs/10-results.md).

## Documentation

[docs/](docs/) is the reference — installation, data, benchmark design, configuration,
running campaigns, analysis, statistics, reproduction, results, repository map and
troubleshooting, plus the pre-registration and the library selection gate.
[docs/README.md](docs/README.md) is the index.

## Data availability

Nothing large is tracked in git. The libraries come from
[ProteinGym 1.3](https://doi.org/10.5281/zenodo.15293562). The campaign log — 557,143
campaigns, one row each — and every derived table are archived on Zenodo under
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

Machine-readable metadata is in [CITATION.cff](CITATION.cff). If you use the corpus rather
than the code, please cite the paper and the Zenodo deposit.

## Licence

Code is [MIT](LICENSE). The deposited data are [CC BY 4.0](LICENSE-DATA) — a software licence
is not the right instrument for a dataset. The redistributed ProteinGym libraries and
structures remain under their own terms.
