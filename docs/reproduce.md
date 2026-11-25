# Reproducing the results

All results in the paper are computed from the archived run log. This takes a few hours on
one machine and needs no cluster, GPU or feature cache.

```bash
bash scripts/00_install.sh && conda activate mldex
bash scripts/01_get_data.sh            # the libraries are needed for the per-library thresholds

# download the run log from Zenodo (10.5281/zenodo.23320790)
# and unpack run_log/ into results/analysis_input/

make reproduce                         # = scripts/04_reduce.sh + scripts/05_analysis.sh
```

`04_reduce.sh` turns the cycle-level logs into `mldex_runs.parquet`, one row per campaign.
`05_analysis.sh` then writes all tables to `results/derived/final/`. The file prefixes are
`T` (main tables), `E` (per-library details), `P` (guidance and selection), `R`
(comparators), `G` (grouped transfer), `PAT` (patience-free runs) and `AUDIT`. The
individual programs are listed in [tools/README.md](../tools/README.md).

When we tested this, 90 of the 91 output files were byte-identical to the deposited ones.
The last one differs in the 16th significant digit of one bootstrap bound.

## Checking the output

```bash
cat results/derived/final/AUDIT_report.json
```

`mldex_audit.py` recomputes the main numbers independently. It should report 557,143
campaigns in the log, 516,068 without Gaussian process, 365,563 analysed, 16 landscapes, 28
representations, 0 duplicate run IDs and 0 empty design cells.

## Notes

- `zeroshot.csv` needs a cached language-model matrix, so the archived file is used by
  default. Set `MLDEX_RESCORE_ZEROSHOT=1` to recompute it from your own cache.
- `mldex_config_guide.py --include-esmc` adds ESM-C to the configuration guide. The
  published guide doesn't use this flag, so leave it off if you want the published numbers.
- Wall-clock times (`wall_s`) depend on the hardware and won't match.
- If you get `No module named 'mldex_estimators'`, run the tools from the repository root or
  use `scripts/05_analysis.sh`.

## From scratch

To rerun the campaigns themselves, see [campaigns.md](campaigns.md). In short:

```bash
python tools/build_campaign_grid.py --out config/campaign_mldex16.json
python -m mldex.run.campaign --grid <grid> --encode-only --shard i/8
MLDEX_SHARD=i/80 MLDEX_TIME_BUDGET_S=72000 bash scripts/03_run_campaign.sh config/campaign_mldex16_nongp.json
bash scripts/04_reduce.sh && bash scripts/05_analysis.sh
```

The patience-free runs:

```bash
for g in 10 20 50 100; do
    bash scripts/03_run_campaign.sh config/campaign_patience_g$g.json \
        results/analysis_input/patience/patience_g$g.csv
done
```
