# 09 Reproducing the results

There are two ways to do this. Almost everyone will want the first one.

## Option A: from the archived run log (a few hours on one machine)

Every table and figure in the paper is computed deterministically from the archived run log.
You don't need a cluster, a GPU or the feature cache.

```bash
# 1. environment
bash scripts/00_install.sh && conda activate mldex

# 2. the libraries (the reduction step recomputes per-library thresholds from them)
bash scripts/01_get_data.sh

# 3. the run log from Zenodo: 10.5281/zenodo.23320790
#    unpack run_log/ into results/analysis_input/

# 4. reduce, then analyse
bash scripts/04_reduce.sh
bash scripts/05_analysis.sh
```

Or, from the top of the repository:

```bash
make reproduce
```

We have tested this. Running the two steps on the archived log reproduces 90 of the 91
derived files byte for byte. The last one differs in the 16th significant digit of one
bootstrap confidence bound, which comes from the order of a floating-point sum. The audit
matches the reported values for all four main estimates.

Figures are not produced here and their code is not part of this repository. None of the
results depend on a plot, and nothing in the pipeline imports matplotlib. The figures in
the paper were made separately for the manuscript.

Two files can't be rebuilt from the log alone, and both are included in the archive:

- `zeroshot.csv`, the zero-shot comparator, needs a cached language-model matrix. Set
  `MLDEX_RESCORE_ZEROSHOT=1` to recompute it from a cache you have built; otherwise the
  archived file is used.
- `tables/landscape_covariates.csv` is computed from the libraries, and
  `scripts/05_analysis.sh` creates it if it is missing.

### Checking the result

```bash
cat results/derived/final/AUDIT_report.json
```

The audit recomputes all main numbers independently of the programs that made the tables.
It should report 557,143 campaigns in the log, 516,068 without Gaussian process, 365,563
analysed, 16 landscapes, 28 representations, 0 duplicate run IDs and 0 empty design cells.

## Option B: from scratch (about 650,000 CPU hours)

Only worth it if you want to change the design. Please read
[06 Running campaigns](06-running-campaigns.md) first, and run a single shard before you
commit a large allocation.

```bash
python tools/build_campaign_grid.py --out config/campaign_mldex16.json
python -m mldex.run.campaign --grid <grid> --encode-only --shard i/8   # about 694 GB of features

# one shard per worker; each writes its own CSV and resumes from it
MLDEX_SHARD=i/80 MLDEX_TIME_BUDGET_S=72000 bash scripts/03_run_campaign.sh config/campaign_mldex16_nongp.json

bash scripts/04_reduce.sh && bash scripts/05_analysis.sh
```

How you schedule the 80 shards is up to you; the runner doesn't care. It takes
`--shard i/K`, stops cleanly and exits with code 75 when `--time-budget-s` runs out, and
resumes from its own output CSV, which is all a batch scheduler needs. We don't include
submission scripts, because ours were written for the two clusters the published campaign
ran on and wouldn't work elsewhere.

The patience-free arm is a separate and much smaller campaign:

```bash
for g in 10 20 50 100; do
    bash scripts/03_run_campaign.sh config/campaign_patience_g$g.json \
        results/analysis_input/patience/patience_g$g.csv
done
```

## What won't reproduce exactly

- **Wall-clock times.** `wall_s` depends on the hardware. The cost-adjusted comparison
  (Figure 10 in the paper) uses a cost model calibrated on the hardware of the published
  campaign, not yours.
- **The earlier four-landscape data set.** That code set no global seed, and its initial
  draw used an unstable sort on a column that is a placeholder zero for most variants. Which
  variants started a campaign therefore depended on the numpy build. Re-running its
  selection on a different build reproduced only 2 of 54 cells, so for that data set the
  archived log, not the code, is the reference. The campaign in this repository doesn't have
  this problem: a campaign is fully determined by `(config, seed)`, and a smoke test checks
  this.
- **ESM-C features from scratch.** The read-out layer is chosen per library on held-out data.
  The chosen layers are stored in `config/esmc_layers.json`, but re-running the layer search
  on different hardware may pick a different layer. That is normal variation, not a bug.

## Overview of the pipeline

```
ProteinGym 1.3 ──► data/libraries/*.csv
                        │
                        ├──► feature cache (694 GB, optional)
                        │            │
                        │            ▼
                        │     campaign logs ──► mldex_runs.parquet
                        │                              │
                        └──────────────────────────────┤
                                                       ▼
                                        results/derived/final/*.csv
```

Anything after this point, such as figures or the paper itself, is made elsewhere and is not
part of this repository.
