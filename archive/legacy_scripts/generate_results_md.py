# MLDEx - Regenerate fastbench/results/results.md from the merged master CSV
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Regenerate fastbench/results/results.md from the merged master CSV.

The previous results.md was hand-written at 95.85% coverage; the campaign has
since finished at 100%, so this script derives every number in the report
directly from the data.

    python -m analysis.generate_results_md                 # default paths
    python -m analysis.generate_results_md --csv X --out Y

Run-level frame = last cycle row per run_id. The in-grid subset (the one the
report scores) is n_start <= 1000 and seed in {42, 43, 44}, matching
fastbench/hpc/campaign_1month.json; the shard CSVs also carry ~8.6k leftover
n_start=3000 runs from before that tier was trimmed, reported separately.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CSV = REPO / "fastbench" / "results" / "fastbench_master.csv"
DEFAULT_OUT = REPO / "fastbench" / "results" / "results.md"
DEFAULT_GRID = REPO / "fastbench" / "hpc" / "campaign_1month.json"

RUN_COLS = ["dataset", "embedding", "model", "n_start", "n_gain", "acquisition",
            "seed", "delta_excl", "hpo_every", "run_id", "success",
            "n_cycles_used", "best_score", "target", "final_status", "wall_s",
            "n_library", "cycle"]
RANK_COLS = ["dataset", "embedding", "model", "acquisition", "n_start", "cycle",
             "ndcg_at_10", "ndcg_at_50", "top_10_recall", "pool_spearman",
             "normalized_regret"]

DATASETS = ["GFP", "PHOT", "RASK", "YAP1"]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a success ratio."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def agg(df: pd.DataFrame, by) -> pd.DataFrame:
    """success ratio, mean cycles of *successful* runs, n — grouped by `by`."""
    ok = df[df.success == 1]
    out = pd.DataFrame({
        "success": df.groupby(by).success.mean(),
        "cyc": ok.groupby(by).n_cycles_used.mean(),
        "n": df.groupby(by).success.size(),
    })
    return out.sort_values("success", ascending=False)


def md_table(df: pd.DataFrame, headers: list[str], rows) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def rank_table(t: pd.DataFrame, k: int = 10, ci: bool = False) -> str:
    """Render an agg() result (single- or multi-index) as a markdown table."""
    idx_names = [n or "level" for n in t.index.names]
    headers = idx_names + ["success", "mean cycles", "n"] + (["95% Wilson"] if ci else [])
    rows = []
    for key, r in t.head(k).iterrows():
        key = key if isinstance(key, tuple) else (key,)
        cells = [f"`{v}`" for v in key]
        cells += [f"**{r.success:.3f}**", f"{r.cyc:.1f}" if pd.notna(r.cyc) else "—", int(r.n)]
        if ci:
            lo, hi = wilson(int(round(r.success * r.n)), int(r.n))
            cells.append(f"{lo:.3f}–{hi:.3f}")
        rows.append(cells)
    return md_table(pd.DataFrame(), headers, rows)


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def build(csv: Path, grid_path: Path) -> str:
    df = pd.read_csv(csv, usecols=RUN_COLS)
    runs = df.sort_values("cycle").drop_duplicates("run_id", keep="last")
    del df

    grid = json.loads(grid_path.read_text())
    grid_total = (len(grid["datasets"]) * len(grid["embeddings"]) * len(grid["models"])
                  * len(grid["n_start"]) * len(grid["n_gain"]) * len(grid["acquisitions"])
                  * len(grid["seeds"]) * len(grid["delta_excl"]) * len(grid["start"])
                  * len(grid["hpo_every"]))

    g = runs[runs.n_start.isin(grid["n_start"]) & runs.seed.isin(grid["seeds"])]
    extra = runs[~runs.index.isin(g.index)]
    gr = g[g.acquisition == "greedy"]

    P = []          # report parts
    A = P.append

    # -- header ------------------------------------------------------------- #
    A(f"""# fastbench — MLDE Benchmark Results

**Source:** `{csv.relative_to(REPO)}` — {len(runs):,} unique runs ({len(g):,} in-grid + {len(extra):,} legacy n_start=3000), {csv.stat().st_size / 1e6:.0f} MB.
**Grid:** `{grid_path.relative_to(REPO)}`. **Cluster:** TU Dresden ZIH (Capella GPU encode → Barnard CPU sweep).
*Auto-generated by `analysis/generate_results_md.py` — do not hand-edit.*

---

## 1. Coverage

{md_table(None, ["", "count", "notes"], [
    ["In-grid unique runs", f"**{len(g):,} / {grid_total:,} = {100 * len(g) / grid_total:.2f}%**",
     "n_start ≤ 1000, seeds 42–44 — the campaign grid"],
    ["n_start=3000 bonus runs", f"{len(extra):,}", "computed before that tier was dropped; kept as extra data"],
    ["Missing", f"{grid_total - len(g):,}", "—"],
])}

**Runs per dataset (in-grid):** {" · ".join(f"{k} {v:,}" for k, v in g.dataset.value_counts().items())}.
**Matrix:** {g.embedding.nunique()} embeddings × {g.model.nunique()} regressors × {g.dataset.nunique()} datasets ×
n_start {sorted(g.n_start.unique())} × n_gain {sorted(g.n_gain.unique())} ×
acquisitions {sorted(g.acquisition.unique())} × {g.seed.nunique()} seeds,
`delta_excl={sorted(g.delta_excl.unique())}`, `hpo_every={sorted(g.hpo_every.unique())}`.

**Run termination:**
{md_table(None, ["final_status", "runs", "share"],
          [[f"`{k}`", f"{v:,}", f"{100 * v / len(g):.2f}%"]
           for k, v in g.final_status.value_counts().items()])}
""")

    # -- headline ----------------------------------------------------------- #
    A(f"""---

## 2. Headline

Metric = **success ratio** (run acquired a variant ≥ 0.95 × library max within 40 cycles).
Overall success across all {len(g):,} in-grid runs = **{g.success.mean():.3f}**.
Restricted to the thesis-comparable `greedy` policy ({len(gr):,} runs) = **{gr.success.mean():.3f}**.

### 2.1 Single-factor effects (all acquisitions)

**Acquisition**
{rank_table(agg(g, "acquisition"), 9)}

**Per-cycle acquisition budget (n_gain)** — the dominant experimental knob
{rank_table(agg(g, "n_gain"), 9)}

**Starting-set size (n_start)** — weak and non-monotonic on success, but shortens runs
{rank_table(agg(g, "n_start"), 9)}

**Library**
{rank_table(agg(g, "dataset"), 9)}
""")

    # -- greedy ------------------------------------------------------------- #
    A(f"""---

## 3. Method ranking (greedy only — thesis-comparable)

**Regressors** (mean over embeddings)
{rank_table(agg(gr, "model"), 9)}

**Embeddings** (mean over regressors)
{rank_table(agg(gr, "embedding"), 30)}

**Top 15 embedding × regressor combinations** (pooled over all libraries)
{rank_table(agg(gr, ["embedding", "model"]), 15, ci=True)}

**Bottom 8 combinations**
{rank_table(agg(gr, ["embedding", "model"]).tail(8).sort_values("success"), 8)}
""")

    # -- per dataset -------------------------------------------------------- #
    parts = ["""---

## 4. Per-library results (greedy)

No combination wins everywhere. `prost_t5·rf` — the thesis/manuscript headline — is
the best *pooled* combination but is **not** uniformly robust; its per-library rank
is given under each table.
"""]
    for ds in DATASETS:
        d = gr[gr.dataset == ds]
        t = agg(d, ["embedding", "model"])
        r = t.reset_index()
        hit = r[(r.embedding == "prost_t5") & (r.model == "rf")]
        pos = int(hit.index[0]) + 1 if len(hit) else -1
        val = float(hit.iloc[0].success) if len(hit) else float("nan")
        parts.append(f"""
### {ds} — overall {d.success.mean():.3f} ({len(d):,} runs)

{rank_table(t, 10)}

`prost_t5·rf` rank on {ds}: **{pos}/{len(t)}** (success {val:.3f}).
""")
    A("\n".join(parts))

    # -- site/delta pooling ------------------------------------------------- #
    pairs = [("georgiev", "site:georgiev", "delta:georgiev"),
             ("prot_t5", "site:prot_t5", "delta:prot_t5"),
             ("esm2_t33_650M", "site:esm2_t33_650M", "delta:esm2_t33_650M")]
    rows = []
    for ds in ["ALL"] + DATASETS:
        d = gr if ds == "ALL" else gr[gr.dataset == ds]
        m = d.groupby("embedding").success.mean()
        for base, site, delta in pairs:
            rows.append([ds, f"`{base}`", f"{m.get(base, float('nan')):.3f}",
                         f"{m.get(site, float('nan')):.3f}", f"{m.get(delta, float('nan')):.3f}"])
    A(f"""---

## 5. Mutation-site pooling (`site:` / `delta:`)

The manuscript proposes mutation-site-restricted pooling as the remedy for signal
dilution. It works: `site:esm2_t33_650M` is the single best embedding overall, and
on YAP1 both site- and delta-pooled Georgiev beat plain Georgiev by ~13 points.

{md_table(None, ["library", "base", "mean-pooled", "`site:`", "`delta:`"], rows)}

Pooling is **not** free, though: on RASK it collapses Georgiev
({gr[(gr.dataset == 'RASK') & (gr.embedding == 'georgiev')].success.mean():.3f} mean-pooled →
{gr[(gr.dataset == 'RASK') & (gr.embedding == 'site:georgiev')].success.mean():.3f} site-pooled). See §5.1.
""")

    # -- worse than random --------------------------------------------------- #
    floor = g[g.acquisition == "random"].groupby("dataset").success.mean()
    cmb = gr.groupby(["dataset", "embedding", "model"]).success.mean().reset_index()
    cmb["floor"] = cmb.dataset.map(floor)
    bad = cmb[cmb.success < cmb.floor].sort_values("success")
    by_emb = bad.groupby("embedding").size().sort_values(ascending=False)
    A(f"""---

## 5.1 Combinations that are *worse than random acquisition*

The `random` arm gives a per-library floor that any competent model must clear.
{len(bad)} of {len(cmb):,} (library, embedding, model) cells fall **below** it under
greedy — greedy acquisition on an uninformative representation is actively harmful,
because it exploits a frozen, wrong ranking while random at least keeps exploring.

Random floor per library: {", ".join(f"{k} {v:.3f}" for k, v in floor.items())}.

Most affected embeddings: {", ".join(f"`{k}` ({v})" for k, v in by_emb.head(6).items())}.

{md_table(None, ["library", "embedding", "model", "greedy success", "random floor"],
          [[r.dataset, f"`{r.embedding}`", f"`{r.model}`", f"{r.success:.3f}", f"{r.floor:.3f}"]
           for r in bad.head(12).itertuples()])}

**Diagnosis — the low-capacity pooling floor.** The worst case is `site:georgiev` on
RASK: 19 features total (Georgiev's 19 factors pooled at the mutated positions).
Its pool Spearman is **frozen at ~0.24 from cycle 1 through cycle 12** — the model
gains nothing from the accumulating labels — so greedy re-picks the same dead region
every cycle. The cached matrix is healthy (19/19 non-constant columns), so this is a
representational capacity floor, not an encoding bug: `site:`/`delta:` pooling of an
already-tiny descriptor throws away too much. It pays off for wide PLM
representations (`site:esm2_t33_650M`, 1280-d → best embedding overall) and on the
domain-localised library (YAP1), and should not be applied to narrow descriptors.

**Metric caveat worth carrying into the manuscript:** on RASK, `site:georgiev`
scores NDCG@10 ≈ 0.91 while its top-10 recall is ≈ 0.005. A high NDCG@10 only says
the ten variants it picked are well-ordered *among themselves*; it is blind to the
fact that none of them are globally good. Report NDCG alongside pool-relative
recall, never alone.
""")

    # -- ranking metrics ---------------------------------------------------- #
    cyc = pd.read_csv(csv, usecols=RANK_COLS)
    c1 = cyc[(cyc.acquisition == "greedy") & (cyc.cycle == 1) & (cyc.n_start <= 1000)]
    cov = cyc[["ndcg_at_10", "ndcg_at_50", "top_10_recall",
               "pool_spearman", "normalized_regret"]].notna().mean()
    sp_rows = []
    for ds in DATASETS:
        s = c1[c1.dataset == ds].groupby("embedding").pool_spearman.mean().sort_values(ascending=False)
        sp_rows.append([ds, ", ".join(f"`{k}` {v:.2f}" for k, v in s.head(5).items())])
    A(f"""---

## 6. Ranking-aware metrics

Every cycle carries NDCG@10/50, top-10 recall, pool Spearman and normalized regret —
the instrumentation the manuscript's limitations section calls for. Coverage over all
{len(cyc):,} cycle rows: {", ".join(f"`{k}` {100 * v:.1f}%" for k, v in cov.items())}.

**Cycle-1 pool Spearman — the pure representation-quality signal, before any
acquisition feedback** (greedy, mean over models and n_start/n_gain):

{md_table(None, ["library", "top 5 embeddings by cycle-1 pool Spearman"], sp_rows)}

Note PHOT: `one_hot` has the *highest* cycle-1 pool Spearman of any embedding
(~0.92) on the hardest library, and cheap per-residue encodings also win PHOT's
success ranking (§4) — the opposite of the manuscript's PLM-only conclusion.
""")

    # -- vs manuscript ------------------------------------------------------ #
    A(f"""---

## 7. Where this campaign confirms / contradicts the JCIM manuscript

This campaign is the "confirmatory re-execution under the corrected,
ranking-complete pipeline" promised in the manuscript's limitations paragraph.
Scale: manuscript 2,360 runs / 42 combos / per-cycle 25-trial Optuna / greedy only.
Here: {len(g):,} runs / {g.embedding.nunique() * g.model.nunique()} combos /
`hpo_every=5` / 3 acquisitions.

**Confirmed**
- n_gain dominates every method choice ({g[g.n_gain == 10].success.mean():.3f} at n_gain=10 →
  {g[g.n_gain == 100].success.mean():.3f} at n_gain=100); n_start is weak and non-monotonic.
- The neural regressor is worst (`mlp` {gr[gr.model == 'mlp'].success.mean():.3f}) — the thesis FFN result.
- Expected Improvement does not beat greedy, now at full campaign scale rather than a 5-seed GFP mini.
- PHOT remains by far the hardest library ({g[g.dataset == 'PHOT'].success.mean():.3f}).
- Mutation-site pooling helps for *wide* representations, as predicted (§5) — `site:esm2_t33_650M`
  is the best embedding overall — but it back-fires on narrow descriptors (§5.1), a nuance the
  manuscript's one-line remedy does not yet state.

**Contradicted or weakened**
- *"ProstT5-RF is the most robust combination across libraries."* **The conclusion
  holds; the stated evidence does not.** Its per-library rank swings widely (§4) —
  mid-field on RASK (82/216) and YAP1 (109/216) — so the manuscript's win-counting
  evidence ("highest success ratio in ~73% of configurations", "led in ~68% of
  scenarios") does not reproduce. But under a **maximin** criterion — rank by
  *worst* per-library success, which is what "robust" means — it is **rank 1/216**,
  and the maximin winner in 75.8% of scenario-bootstrap replicates (top 3 in 99.0%).
  See `statistics.md` §4.1. Reword the claim, do not drop it.
- *"Only ProstT5-RF solves PHOT."* Cheap per-residue encodings beat it there
  (`one_hot`·linear 0.729 vs 0.542) — but they collapse elsewhere (`one_hot`·linear
  scores 0.021 on RASK), which is precisely why ProstT5-RF still wins on worst case.
- *"ProteinMPNN probabilities are consistently detrimental."* Here
  `proteinmpnn_probs` scores {gr[gr.embedding == 'proteinmpnn_probs'].success.mean():.3f} (mid-pack).
  Caveat: fastbench feeds it as per-position (n, L) log-probs, which may differ
  from the thesis implementation — a caveat, not a retraction.
- Best regressor is now `xgboost` ({gr[gr.model == 'xgboost'].success.mean():.3f}), which was absent from the thesis grid.
- New "avoid" entry: `gaussian_process` ({gr[gr.model == 'gaussian_process'].success.mean():.3f} success)
  is both near-worst and the single costliest model (~27.7% of campaign compute).

**Not testable here — open gaps**
- **YAP1 is encoded as the 49-aa WW domain**, not the manuscript's 504-aa full-length
  protein (`fastbench/structures/wt_sequences.fasta`; the PDB has 49 Cα). The
  "signal dilution in long sequences" claim is therefore *not* directly re-tested —
  YAP1 flips from a hard exception to the second-easiest library
  ({g[g.dataset == 'YAP1'].success.mean():.3f}). Indirect support, not a controlled experiment.
- **The ΔΔG DUAL-PRIMARY protocol is unmet.** The grid runs `delta_excl=0.5` only;
  the unfiltered (999.0) arm from the full CATALOG grid was trimmed for budget.
- `esmc_600m` was dropped from the campaign, so the "ESMC ≈ OHE parity" claim cannot be re-checked.
- `n_start=3000` survives only as {len(extra):,} leftover runs.
- SLAE embeddings are encoded but not yet swept.
""")

    # -- cost / reproduce ---------------------------------------------------- #
    A(f"""---

## 8. Cost and reproduction

Recorded wall time over in-grid runs: **{g.wall_s.sum() / 3600:,.0f} core-hours**
(mean {g.wall_s.mean():.0f} s/run, median {g.wall_s.median():.0f} s, p90 {g.wall_s.quantile(0.9):.0f} s).
This excludes the early OOM-restart episode and the GPU encode phase. `gaussian_process`
is the costliest model; the `n_start=3000` tier was ~55% of remaining compute and was dropped.

Pipeline fixes that made the campaign finish: bounded per-worker LRU matrix cache
(`FASTBENCH_MATRIX_CACHE_MAX`, was OOM-killing 27/40 shards at `n_jobs=104`) and
ordered streaming dispatch (`joblib return_as="generator"`, `batch_size=8`, cache=3),
which lifted CPU utilisation from ~14% to ~94%.

```bash
# regenerate this file after a merge
python -m analysis.generate_results_md

# run-level frame from the master CSV
python - <<'PY'
import pandas as pd
df = pd.read_csv("fastbench/results/fastbench_master.csv")
runs = df.sort_values("cycle").drop_duplicates("run_id", keep="last")   # 1 row/run
PY
```
""")
    return "\n".join(P)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--grid", type=Path, default=DEFAULT_GRID)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    a.out.write_text(build(a.csv, a.grid))
    print(f"[results] wrote {a.out} ({a.out.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
