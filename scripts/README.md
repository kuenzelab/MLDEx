# scripts/

The user-facing surface. Each one is a thin wrapper that sets `PYTHONPATH`, checks its
inputs, fails loudly, and calls into `tools/` or `src/mldex/`. There is no logic here that
is not also reachable by hand.

Run them in order the first time.

| | | |
|---|---|---|
| `00_install.sh` | environment, editable install, smoke tests | idempotent |
| `01_get_data.sh` | ProteinGym 1.3 → the 16 libraries, checksummed and verified | ~1.2 GB download |
| `02_demo.sh` | eight campaigns on YAP1, end to end | a few minutes |
| `03_run_campaign.sh` | a campaign grid, locally or as one shard | asks before starting |
| `04_reduce.sh` | cycle logs → one row per campaign | |
| `05_analysis.sh` | → every analysis result in `results/derived/final` | |
| `06_build_archive.sh` | assemble the Zenodo deposit | |

**Figures are not in this chain.** No analysis result depends on plotting, and nothing here
imports matplotlib. The manuscript figures are built separately, and only if you want them:

```bash
bash tools/figures/build_figures.sh        # 21 figures, PDF and 600 dpi PNG
bash tools/manuscript/build_numbers.sh     # the LaTeX macros the manuscript cites
```

`make <target>` runs the same thing: `make demo`, `make analysis`, `make reproduce`.

## Environment variables they honour

| variable | effect |
|---|---|
| `MLDEX_DATA_DIR`, `MLDEX_PDB_DIR` | where the libraries and structures are |
| `MLDEX_JOBS` | parallelism |
| `MLDEX_CYCLES` | cycle cap |
| `MLDEX_RUNS`, `MLDEX_FINAL`, `MLDEX_PATIENCE` | input and output paths for the analysis |
| `MLDEX_TEX` | send the manuscript macros to a manuscript tree instead of `results/` |
| `MLDEX_YES=1` | skip the confirmation prompts, for batch jobs |
| `MLDEX_RESCORE_ZEROSHOT=1` | recompute the zero-shot comparator instead of using the archived one |

Full reference: [docs/05-configuration.md](../docs/05-configuration.md).
