# MLDEx documentation

This folder documents the benchmark in detail. The main README is a short introduction;
the pages here go into everything else.

## Getting started

| Page | Contents |
|---|---|
| [01 Installation](01-installation.md) | the two conda environments, why there are two, what needs a GPU |
| [02 Quickstart](02-quickstart.md) | eight campaigns on one library, from start to finish |
| [03 Data](03-data.md) | the 16 libraries, where they come from, how to check them |

## The benchmark

| Page | Contents |
|---|---|
| [04 Benchmark design](04-benchmark-design.md) | the factorial design, the campaign protocol, the endpoints |
| [05 Configuration](05-configuration.md) | the files in `config/` and how to change a factor |
| [06 Running campaigns](06-running-campaigns.md) | grids, sharding, resuming and compute cost |

## From the run log to the results

| Page | Contents |
|---|---|
| [07 Analysis](07-analysis.md) | the reduction step, the analysis population, the derived tables |
| [08 Statistics](08-statistics.md) | estimators, clustering, bootstraps, multiple testing |
| [09 Reproducing the results](09-reproducing-the-results.md) | the exact steps, and what can and cannot be re-run |
| [10 Results](10-results.md) | the findings, with numbers and the file each one comes from |

## Reference

| Page | Contents |
|---|---|
| [11 Repository map](11-repository-map.md) | what each directory and script is for |
| [12 Troubleshooting](12-troubleshooting.md) | common problems and how to fix them |
| [Pre-registration](preregistration.md) | the analysis plan, written before the campaigns were run |
| [Library selection](library-selection-gate.md) | how the 16 libraries were chosen |
| [Library verification](library-verification.md) | each library checked against ProteinGym 1.3 |

## Terms used in these pages

- A **campaign** (sometimes called a run) is one simulated directed-evolution experiment:
  one library, one configuration, at most 40 cycles. Campaigns are the unit of analysis.
- A **scenario** is one cell of the design, i.e. one combination of all factors. A campaign
  is a scenario run with one particular seed.
- The **representation** turns a variant into a feature vector, the **regressor** is the
  model fitted to those features, the **acquisition** strategy decides which variants are
  tested next, and the **batch size** (`n_gain`) is how many variants are tested per cycle.
  `n_start` is the size of the initial labelled set.
- An **assay** is one measured variant. Budgets are given in assays. "Total assays" includes
  the initial set, which makes a real difference to the results; see
  [10 Results](10-results.md).
