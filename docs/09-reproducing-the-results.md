# 09 — Reproducing the results

Two routes. Almost everyone wants the first.

## Route A — from the archived run log (hours, one machine)

Every table and every figure in the paper is a deterministic function of the archived run log.
No cluster, no GPU, no feature cache.

```bash
# 1. environment
bash scripts/00_install.sh && conda activate mldex

# 2. the libraries (the reduction recomputes per-library thresholds from them)
bash scripts/01_get_data.sh

# 3. the run log, from Zenodo -- see docs/13-zenodo-archive.md
#    unpack run_log/ into results/analysis_input/

# 4. reduce, then analyse
bash scripts/04_reduce.sh
bash scripts/05_analysis.sh
```

Or, from the top of the repository:

```bash
make reproduce
```

**This has been verified.** Re-running the two stages on the archived log returns 90 of the
91 derived files byte for byte; the 91st differs in the sixteenth significant digit of one
bootstrap confidence bound, a floating-point summation-order artefact. The audit agrees with
the manuscript on all four headline estimates.

**Figures are not part of this**, and are not part of this repository. No result depends on
a plot and nothing in the chain imports matplotlib; the figures in the Zenodo deposit are a
manuscript artefact.

Two things do not rebuild from the log alone, and both ship with the archive:

- `zeroshot.csv`, the label-free comparator, needs a cached language-model matrix. Set
  `MLDEX_RESCORE_ZEROSHOT=1` to recompute it from a cache you have built; otherwise the
  archived file is used.
- `tables/landscape_covariates.csv` is computed from the libraries, and
  `scripts/05_analysis.sh` computes it if it is missing.

### Checking the result

```bash
cat results/derived/final/AUDIT_report.json
```

The audit recomputes every headline number independently of the tools that made the tables.
It should report 557,143 campaigns in the log, 516,068 non-Gaussian-process, 365,563 analysed,
16 landscapes, 28 representations, 0 duplicate run ids and 0 empty design cells.

## Route B — from nothing (≈650,000 CPU-hours)

Only if you intend to change the design. Read
[06 — Running campaigns](06-running-campaigns.md) first, and run one shard before committing
a large allocation.

```bash
python tools/build_campaign_grid.py --out config/campaign_mldex16.json
python -m mldex.run.campaign --grid <grid> --encode-only --shard i/8   # ~694 GB of features

# one shard per worker; each writes its own CSV and resumes from it
MLDEX_SHARD=i/80 MLDEX_TIME_BUDGET_S=72000 bash scripts/03_run_campaign.sh config/campaign_mldex16_nongp.json

bash scripts/04_reduce.sh && bash scripts/05_analysis.sh
```

How you schedule those 80 shards is yours — the runner does not care. It takes `--shard i/K`,
stops cleanly when `--time-budget-s` is spent and exits **75**, and resumes from its own
output CSV, which is all a batch scheduler needs. This repository ships no submission scripts:
they were specific to the two clusters the published campaign ran on and would mislead
anywhere else.

The patience-free arm is a separate, much smaller campaign:

```bash
for g in 10 20 50 100; do
    bash scripts/03_run_campaign.sh config/campaign_patience_g$g.json \
        results/analysis_input/patience/patience_g$g.csv
done
```

## What will not reproduce exactly, and why

- **Wall-clock times.** `wall_s` is hardware. The cost-adjusted frontier (Figure 10) uses a
  cost model calibrated on the published campaign's hardware, not on yours.
- **The predecessor four-landscape corpus.** It set no global seed, and its initial-set draw
  used a non-stable sort over a column that is a placeholder zero for most variants, so which
  variants seeded a campaign depended on the numpy build. Re-running its selection on a
  different build reproduced 2 of 54 cells. For that corpus the archived log, not the code,
  was the primary artefact. **The campaign in this repository does not have that problem**:
  a campaign is a function of `(config, seed)`, and a smoke test asserts it.
- **Anything involving ESM-C from scratch.** The read-out layer is chosen per library on
  held-out data. The chosen layers are frozen in `config/esmc_layers.json`; re-running the
  sweep on different hardware may choose differently, and that is a legitimate source of
  variation rather than a bug.

## The chain, as a diagram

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

Everything below that line — figures, the manuscript's LaTeX macros — is optional and lives
outside `scripts/`.
