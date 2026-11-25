# tools/

The Python programs that the scripts in `scripts/` call. If you only need one step, you can
run the program directly; if you want the whole chain, use the scripts. Most of them take
`--runs`, `--out` and a few other options, and each one prints the files it wrote.

Run them from the repository root with `PYTHONPATH=src`.

## Pipeline

| Program | Input → output |
|---|---|
| `prepare_libraries.py` | ProteinGym download → the 16 libraries, checked |
| `build_campaign_grid.py` | `config/*.yaml` → grid JSON |
| `estimate_campaign.py` | grid → estimated compute cost |
| `mldex_reduce.py` | per-cycle logs → `mldex_runs.parquet`, one row per campaign |

## Tables

| Program | Output |
|---|---|
| `mldex_estimators.py` | shared estimators used by the other programs, plus a descriptive summary |
| `mldex_final_tables.py` | `T0`–`T7`: library table, factor ranking, transfer, contrasts |
| `mldex_extra_tables.py` | `E1`–`E6`: per-library details |
| `mldex_positive_results.py` | `P1`–`P3`: guidance premium, selection rules, recovery |
| `mldex_config_guide.py` | `config_A100/`, `config_A400/`: the configuration guide |
| `mldex_group_transfer.py` | `G1`: transfer gap with stricter grouping |
| `mldex_full_matrix_table.py` | `E6_all_combos_by_library.csv`: all 10,752 cells |
| `mldex_patience.py` | `PAT`: campaigns without the patience stopping rule |
| `mldex_zeroshot_baseline.py` | `zeroshot.csv`: the zero-shot comparator (needs the feature cache) |
| `mldex_comparators.py` | `R1`–`R4`: guidance premium at equal total budget, zero-shot comparator, bounds on selection |
| `mldex_audit.py` | `AUDIT_*`: independent recomputation of the main numbers |

Plotting, manuscript and cluster submission code are not part of this repository, as they
are not needed to run campaigns or compute the results.

## How results are produced

We don't copy any numbers by hand. Every value is written by one of these programs into
`results/derived/final/` and read from there. If you need a number that none of them
produces yet, please add it to the relevant program instead of computing it separately.
See [docs/07-analysis.md](../docs/07-analysis.md).
