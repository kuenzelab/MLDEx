# 05 Configuration

Everything that defines the design is in `config/`. No factor level is hard-coded in the
simulation. The grid is built from these files and saved as JSON before anything runs, so
the design that was actually executed is a file you can diff.

## Files

| File | Contents |
|---|---|
| `factors.yaml` | the factorial design: level lists, cycle cap, patience, endpoints, global seed |
| `libraries.yaml` | the 16 libraries with their ProteinGym IDs, types and variant counts |
| `representations.yaml` | the 28 representations, grouped into families |
| `regressors.yaml` | the 9 regressors and the tuning budget each one gets |
| `campaign_mldex16.json` | the full grid, generated from the four files above |
| `campaign_mldex16_nongp.json` | the same grid without `gaussian_process`; this is what was run |
| `campaign_demo.json` | the eight campaigns for the quickstart |
| `campaign_patience_g*.json` | the patience-free arm, one grid per batch size |
| `esmc_layers.json` | the ESM-C read-out layer per library, chosen on held-out data |
| `proteingym_1.3_catalogue.csv` | the ProteinGym catalogue the libraries were checked against |

## Regenerating the grid

```bash
python tools/build_campaign_grid.py --out config/campaign_mldex16.json
```

This reads `libraries.yaml`, `representations.yaml`, `regressors.yaml` and `factors.yaml`
and writes out all combinations. If you change a level in one of the YAML files and
regenerate, the grid changes accordingly. There is no second place you need to edit.

## What a grid file looks like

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

Each campaign is one combination of these values. Its `run_id` is the configuration joined
with pipes (`YAP1|georgiev|rf|n100|g50|greedy|s42|d999.0|uniform|h5`). Because of this,
resuming needs no extra bookkeeping: any run already in the output CSV is simply not run
again.

### Two fields that are not factors

- **`delta_excl`** is the threshold for a ΔΔG stability prefilter. `999.0` turns it off,
  which is what the published campaign used. We kept the prefilter because an earlier stage
  of the project used it to select the initial set, and because it has a pitfall worth
  knowing about: on combinatorial libraries it removes most of the top of the landscape.
- **`start`** is the rule for drawing the initial set. `uniform` is what the published
  design uses. `ddg_unstable` reproduces the stability-stratified draw of the earlier code
  and is only there for that purpose. It is not a level of this design.

## Changing the design

**Adding a library.** Add an entry to `libraries.yaml` with its ProteinGym `dms_id`, type
and variant count, then run `scripts/01_get_data.sh` and `tools/build_campaign_grid.py`
again. The variant count is checked against the file, so a typo stops the pipeline instead
of silently entering the design.

**Adding a representation.** Add a branch in `mldex/simulation/embeddings.py` (or in
`extras.py` if it needs a heavy dependency) and add the level to `representations.yaml`
under the right family. If it needs a PDB structure, set `needs_structure` on the family.
Then run `--preflight` to check that your environment can build it.

**Adding a regressor.** Add a branch in `mldex/simulation/regressors.py`, an Optuna search
space in `mldex/simulation/hpo.py`, and an entry in `regressors.yaml` with its
`n_hyperparameters`. The number of trials is computed from that value rather than set by
hand, which keeps the tuning budget fair across models.

**Adding an acquisition function.** Register it in `mldex/simulation/acquisition.py` and
add it to `factors.yaml`. If it needs predictive uncertainty, it should say so;
`regressors.yaml` records which regressors provide uncertainty natively.

After any of these changes, `python tools/estimate_campaign.py` tells you what the new
design will cost before you start it. Please read
[06 Running campaigns](06-running-campaigns.md) first.

## Environment variables

| Variable | Meaning |
|---|---|
| `MLDEX_DATA_DIR` | library CSVs (default `data/libraries`) |
| `MLDEX_DATA_ROOT` | the folder above it; only used by `scripts/01_get_data.sh` |
| `MLDEX_PDB_DIR` | structures (default `data/structures`) |
| `MLDEX_CACHE_DIR` | feature cache (default `cache/`) |
| `MLDEX_SHARD` | `i/K`: run shard *i* of *K* |
| `MLDEX_SUBSHARD` | `j/M`: split a shard further, for slow shards |
| `MLDEX_TIME_BUDGET_S` | stop cleanly and exit with code 75 once this time is used up, so a scheduler can requeue |
| `MLDEX_MATRIX_CACHE_MAX` | maximum number of feature matrices cached per worker; lower it if workers get OOM-killed |
| `MLDEX_RUN_TIMEOUT_S` | give up on a single campaign that takes longer than this |
