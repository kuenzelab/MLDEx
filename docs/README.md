# MLDEx documentation

Everything about the benchmark that is not the code itself. The repository README is a
tutorial; this is the reference.

## Start here

| | |
|---|---|
| [01 — Installation](01-installation.md) | environments, why there are two, what needs a GPU |
| [02 — Quickstart](02-quickstart.md) | eight campaigns on one library, end to end, in minutes |
| [03 — Data](03-data.md) | the 16 libraries, where they come from, how to verify them |

## The benchmark

| | |
|---|---|
| [04 — Benchmark design](04-benchmark-design.md) | the factorial, the campaign protocol, the endpoints |
| [05 — Configuration](05-configuration.md) | every file in `config/`, and how to change a factor |
| [06 — Running campaigns](06-running-campaigns.md) | one machine: grids, sharding, resuming, cost |

## From a run log to the results

| | |
|---|---|
| [07 — Analysis](07-analysis.md) | the reduction, the population, every derived table |
| [08 — Statistics](08-statistics.md) | estimators, clustering, bootstraps, multiplicity |
| [09 — Reproducing the results](09-reproducing-the-results.md) | the exact chain, with what is and is not re-runnable |
| [10 — Results](10-results.md) | the findings, with the numbers and where each comes from |

## Reference

| | |
|---|---|
| [11 — Repository map](11-repository-map.md) | what every directory and script is for |
| [12 — Troubleshooting](12-troubleshooting.md) | the failures you are most likely to hit |
| [13 — Zenodo archive](13-zenodo-archive.md) | what is deposited, and how to rebuild the deposit |
| [Pre-registration](preregistration.md) | the analysis plan, fixed before the campaign ran |
| [Library selection gate](library-selection-gate.md) | why these 16 libraries and not others |
| [Library verification](library-verification.md) | each library checked against ProteinGym 1.3 |
| [Zenodo deposit README](zenodo-readme.md) | the landing text shipped with the deposit |
| [Changelog](changelog.md) | every change, every bug found, and what it cost |

## Conventions used throughout

- A **campaign** (also "run") is one simulated directed-evolution experiment: one library,
  one fixed configuration, up to 40 cycles. It is the unit of analysis.
- A **scenario** is a cell of the design — one combination of every factor — and a campaign
  is a scenario run at one seed.
- **Representation** is how a variant becomes a feature vector; **regressor** is what is
  fitted to those features; **acquisition** is how the next batch is chosen; **batch size**
  (`n_gain`) is how many variants that batch holds; `n_start` is the size of the initial
  labelled set.
- An **assay** is one measured variant. Budgets are counted in assays, and "total assays"
  includes the initial set — the distinction matters, see [10 — Results](10-results.md).
