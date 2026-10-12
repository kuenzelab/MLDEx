# tools/

The programs the `scripts/` drivers call. Run them directly when you want one stage; run the
scripts when you want the chain. Each takes `--runs`, `--out` and friends, and each prints
what it wrote.

Everything here expects `PYTHONPATH=src` and to be run from the repository root.

## The pipeline

| script | in → out |
|---|---|
| `prepare_libraries.py` | ProteinGym download → the 16 named libraries, verified |
| `build_campaign_grid.py` | `config/*.yaml` → a grid JSON |
| `estimate_campaign.py` | a grid → what it will cost |
| `mldex_reduce.py` | cycle logs → `mldex_runs.parquet`, one row per campaign |

## Tables

| script | writes |
|---|---|
| `mldex_estimators.py` | the estimators the rest import, plus a descriptive pass |
| `mldex_final_tables.py` | `T0`–`T7`: library table, factor ordering, transfer, contrasts |
| `mldex_extra_tables.py` | `E1`–`E6`: per-library detail behind each figure |
| `mldex_positive_results.py` | `P1`–`P3`: guidance premium, selection rules, recovery |
| `mldex_config_guide.py` | `config_A100/`, `config_A400/`: the configuration guide |
| `mldex_group_transfer.py` | `G1`: the transfer gap under stricter grouping |
| `mldex_full_matrix_table.py` | `E6_all_combos_by_library.csv`: all 10,752 cells |
| `mldex_patience.py` | `PAT`: the patience-free arm |
| `mldex_zeroshot_baseline.py` | `zeroshot.csv`: the label-free comparator (needs the feature cache) |
| `mldex_revision_numbers.py` | `R1`–`R4`: quantities added in revision |
| `mldex_audit.py` | `AUDIT_*`: every headline number recomputed independently |

## Maintenance

| script | what it does |
|---|---|
| `stamp_headers.py` | re-stamp the canonical header onto every script; `--check` reports drift |
| `build_zenodo_archive.py` | assemble and checksum the deposit |

## What is not here

- **`campaign_ops/`** — bookkeeping that went with a running campaign: shard manifests, the
  completed-run index, per-shard status, makespan estimates, and the two scripts that chose
  the tuning allocation. Useful if you are running a campaign; irrelevant if you are not.
There are no subdirectories. Figure code, manuscript tooling and cluster submission scripts
are not part of this repository: none of them is needed to run a campaign or to compute a
result, and nothing here imports matplotlib.

## The rule these all obey

No result is typed by hand. Everything the paper quotes is written by one of these programs
into `results/derived/final/` and read from there. If the text needs a quantity, add it to a
generator — a number added by hand to `numbers.tex` disappears at the next run without
warning. See [docs/07-analysis.md](../docs/07-analysis.md).
