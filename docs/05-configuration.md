# 05 — Configuration

Everything that defines the design lives in `config/`. No factor level is hard-coded in the
simulation; the grid is built from these files and written out as JSON before anything runs,
so the design that was executed is a file you can diff.

## The files

| file | what it fixes |
|---|---|
| `factors.yaml` | the factorial itself: level lists, cycle cap, patience, endpoints, the global seed |
| `libraries.yaml` | the 16 libraries, their ProteinGym identifiers, types and variant counts |
| `representations.yaml` | the 28 representation levels, grouped into families |
| `regressors.yaml` | the 9 regressors and the tuning allocation each receives |
| `campaign_mldex16.json` | the full grid, **generated** from the four files above |
| `campaign_mldex16_nongp.json` | the same grid without `gaussian_process` — what was actually run |
| `campaign_demo.json` | eight campaigns for the quickstart |
| `campaign_patience_g*.json` | the patience-free arm, one grid per batch size |
| `esmc_layers.json` | the per-library ESM-C read-out layer chosen on held-out data |
| `proteingym_1.3_catalogue.csv` | the upstream catalogue the library set was verified against |
| `leipzig_matrix_shards_80.json` | the frozen shard-to-work mapping of the resumed campaign |

## Regenerating the grid

```bash
python tools/build_campaign_grid.py --out config/campaign_mldex16.json
```

It reads `libraries.yaml`, `representations.yaml`, `regressors.yaml` and `factors.yaml` and
writes the cross product. Change a level in a YAML file, regenerate, and the grid follows —
there is no second place to edit.

## A grid file

```json
{
  "datasets":     ["GFP", "YAP1", ...],
  "embeddings":   ["one_hot", "blosum45", ...],
  "models":       ["linear", "ridge", ...],
  "n_start":      [100, 200, 500, 1000],
  "n_gain":       [10, 20, 50, 100],
  "acquisitions": ["greedy", "ei", "random"],
  "seeds":        [42, 43, 44],
  "delta_excl":   [999.0],
  "start":        ["uniform"],
  "hpo_every":    [5]
}
```

A campaign is one point of this cross product. `run_id` is the configuration joined by pipes
(`YAP1|georgiev|rf|n100|g50|greedy|s42|d999.0|uniform|h5`), which is why resuming a campaign
needs no bookkeeping beyond the output CSV: a run already in the file is not re-run.

### The two fields that are not factors

- **`delta_excl`** is the ΔΔG stability prefilter threshold. `999.0` disables it, and that is
  what the published campaign used. The prefilter is kept because it is how the predecessor
  work selected the initial set, and because it has a failure mode worth showing: on a
  combinatorial library it removes most of the top of the landscape. See
  `archive/analysis_stage1/35_gb1_prefilter_probe.py`.
- **`start`** is the initial-set rule. `uniform` is the published design. `ddg_unstable`
  reproduces the predecessor's stability-stratified draw and exists **only** for that purpose;
  it is not a level of this design.

## Changing the design

**A new library.** Add an entry to `libraries.yaml` with its ProteinGym `dms_id`, type and
variant count, re-run `scripts/01_get_data.sh` and `tools/build_campaign_grid.py`. The count
is checked against the file, so a typo stops the pipeline instead of entering the design.

**A new representation.** Add a branch in `mldex/simulation/embeddings.py` (or
`extras.py` for one that needs a heavy dependency), then add the level to
`representations.yaml` under the right family. Set `needs_structure` on the family if it
reads a PDB. Run `--preflight` to confirm the environment can build it.

**A new regressor.** Add a branch in `mldex/simulation/regressors.py`, an Optuna search
space in `mldex/simulation/hpo.py`, and an entry in `regressors.yaml` with its
`n_hyperparameters`. The trial count is derived from that number, not set by hand — which is
the whole point of the equalised protocol.

**A new acquisition function.** Add it to the registry in
`mldex/simulation/acquisition.py` and to `factors.yaml`. A function that needs predictive
uncertainty should declare it; `regressors.yaml` records which regressors supply it natively.

After any of these, `python tools/estimate_campaign.py` tells you what the new design costs
before you commit to it. Read [06 — Running campaigns](06-running-campaigns.md) first.

## Environment variables

| variable | meaning |
|---|---|
| `MLDEX_DATA_DIR` | library CSVs (default `data/libraries`) |
| `MLDEX_DATA_ROOT` | the directory above it, used only by `scripts/01_get_data.sh` |
| `MLDEX_PDB_DIR` | structures (default `data/structures`) |
| `MLDEX_CACHE_DIR` | feature cache (default `cache/`) |
| `MLDEX_FIG_DIR` | figure output root (figures only; otherwise next to the manuscript, or `figures/`) |
| `MLDEX_TEX` | where the optional manuscript macros are written |
| `MLDEX_SHARD` | `i/K` — run shard *i* of *K* |
| `MLDEX_SUBSHARD` | `j/M` — split one shard further, for stragglers |
| `MLDEX_TIME_BUDGET_S` | stop cleanly and exit 75 so Slurm requeues the job |
| `MLDEX_MATRIX_CACHE_MAX` | per-worker feature-matrix LRU bound; lower it if workers are OOM-killed |
| `MLDEX_RUN_TIMEOUT_S` | abandon a single campaign that exceeds this |
