# MLDEx — benchmark corpus, code and results

**Evaluating the Generalizability of Machine-Learning-Guided Directed Evolution Across
Protein Fitness Landscapes**
Rajarshi SinhaRoy, Alexander Tauber, Georg Künze · 2026

This deposit holds everything needed to check any claim in the paper or rebuild any figure
in it: the code at the tagged commit, the 16 deep mutational scanning libraries, the campaign
log at both the cycle and the campaign level, every derived table, every figure, and the
manuscript.

Code and issues: <https://github.com/Zadak-H/mldex>

## What this is

MLDEx crosses four machine-learning-guided directed evolution (MLDE) decisions in one
balanced factorial across 16 ProteinGym landscapes — how a variant is **represented**
(28 levels), which **regressor** is fitted (9), how the next assay batch is **selected** (3),
and how **large** that batch is (4) — together with the size of the initial labelled set (4)
and three seeds.

The unit of analysis is a **campaign**: one simulated directed-evolution experiment, run to
success, plateau or a 40-cycle cap. That is what distinguishes MLDEx from ProteinGym and
FLIP, which score a model on held-out variants. A configuration can rank beautifully and
still find nothing.

The corpus holds **557,143 campaigns**; 516,068 are analysed after excluding Gaussian-process
runs, and 365,563 after also excluding campaigns whose initial draw already contained a
target.

## Contents

| path | what it is | size |
|---|---|---|
| `code/` | the repository at the tagged commit |  |
| `data/libraries/` | 16 DMS libraries, ProteinGym 1.3, unmodified | ~573 MB |
| `data/structures/` | the matching AlphaFold2 structures | ~5 MB |
| `run_log/mldex_runs.parquet` | **the campaign log, one row per campaign** | ~11 MB |
| `run_log/mldex_runs_thresholds.csv` | per-library endpoint thresholds |  |
| `run_log/raw/*.tar.gz` | the cycle-level logs the parquet was reduced from | ~2.5 GB raw |
| `derived/` | every table the paper reports |  |
| `figures/` | every figure, PDF and 600 dpi PNG, under the paper's numbering |  |
| `manuscript/` | the preprint and its supporting information |  |
| `MANIFEST.csv` | path, size and SHA-256 of every file in this deposit |  |

**Start with `run_log/mldex_runs.parquet`.** One row per campaign, with its configuration,
its outcome, and the endpoint reached at 100, 200 and 400 acquired assays. The cycle-level
tarballs are there so the reduction can be checked, not because most readers need them.

```python
import pandas as pd
runs = pd.read_parquet("run_log/mldex_runs.parquet")
runs.groupby("acquisition")["prim_at_400"].mean()
```

## Verifying the deposit

```bash
python - <<'PY'
import csv, hashlib, pathlib
bad = 0
for r in csv.DictReader(open("MANIFEST.csv")):
    p = pathlib.Path(r["path"])
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if h != r["sha256"]:
        print("MISMATCH", p); bad += 1
print("ok" if not bad else f"{bad} mismatched")
PY
```

## Reproducing the results

Every table and every figure is a deterministic function of the run log. This has been
verified: re-running the pipeline returns 90 of the 91 derived files byte for byte, and the
21 figures pixel for pixel when rendered by the matplotlib pinned in `code/environment.yml`.

```bash
cd code
bash scripts/00_install.sh && conda activate mldex
bash scripts/01_get_data.sh
mkdir -p results/analysis_input && tar xzf ../run_log/raw/historical.tar.gz -C results/analysis_input
tar xzf ../run_log/raw/leipzig.tar.gz  -C results/analysis_input
tar xzf ../run_log/raw/patience.tar.gz -C results/analysis_input
bash scripts/04_reduce.sh
bash scripts/05_analysis.sh
```

That is running and analysis only — no plotting, and nothing in it imports matplotlib. The
figures in `figures/` are a manuscript artefact; rebuild them with
`bash tools/figures/build_figures.sh` if you want them.

`code/docs/` is the full documentation; `code/docs/11-reproducing-the-paper.md` covers the
two routes, and what will not reproduce exactly and why.

## Licences

- **Code** (`code/`): MIT — `LICENSE-CODE.txt`.
- **Data** (`run_log/`, `derived/`, `figures/`): CC BY 4.0 — `LICENSE-DATA.txt`.
- **`data/libraries/` and `data/structures/`** are redistributed unmodified from ProteinGym
  release 1.3 (<https://doi.org/10.5281/zenodo.15293562>) and remain under their own licence
  and attribution.

A software licence is not the right instrument for a dataset, which is why the two are
separate.

## Citation

```
SinhaRoy, R.; Tauber, A.; Künze, G. Evaluating the Generalizability of
Machine-Learning-Guided Directed Evolution Across Protein Fitness Landscapes. 2026.
```

Machine-readable metadata is in `CITATION.cff`. If you use the corpus rather than the code,
please cite the paper and this deposit.
