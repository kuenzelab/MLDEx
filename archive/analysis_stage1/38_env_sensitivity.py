#!/usr/bin/env python3
# MLDEx - Do the GB1 results depend on the software environment they were computed in?
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Do the GB1 results depend on the software environment they were computed in?

The GB1 arm was executed in the anaconda base environment rather than the MLDEx environment
declared in environment.yml -- scikit-learn 1.6.1 against a declared 1.5.1, plus differences in
Python, pandas, scipy and the gradient-boosting libraries. scikit-learn supplies most of the
regressors, so the question is not academic.

Two things are already known and narrow it. The starting draw is byte-identical across the
two environments: the same (library, n_start, seed) yields start_digest bec7d560ed2fc560 in
both, so sampling is portable and only the model fits can differ. And the effects at issue --
the batch crossover and the dependence of the batch effect on the resource held fixed -- are
regressor-agnostic contrasts, so what matters is whether they move, not whether any single
fit reproduces bit for bit.

This compares a MLDEx-environment rerun against the original on the cells the two share:
every (representation, regressor, n_start, n_gain, acquisition, seed) with linear, ridge and
elastic_net, over all eleven descriptor representations. Three levels of agreement are
reported, from strictest to loosest:

  run-level     the fraction of matched run_ids reaching the same success verdict. Exact
                agreement is not expected and not required -- a different BLAS reduction
                order suffices to move a borderline campaign -- but a large disagreement
                would mean the arm is not measuring what it claims.
  signal-level  the crossover and the convention ratio recomputed on the rerun. These are
                what the manuscript asserts, so they are what has to hold.
  cell-level    per-(representation, regressor) success rates, correlated across
                environments, which localises any disagreement rather than averaging it away.

No new simulation. Reads the two mldex_gb1 CSVs.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

warnings.filterwarnings("ignore")
T = S.TABLES
RES = S.ROOT / "mldex" / "results"
ORIG, RERUN = RES / "mldex_gb1.csv", RES / "mldex_gb1_mapenv.csv"
BUDGETS = [100, 200, 300, 400]
COLS = ["run_id", "embedding", "model", "n_start", "n_gain", "acquisition", "seed",
        "success", "final_status"]


def load(p: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = pd.read_csv(p)
    runs = d[COLS].drop_duplicates("run_id")
    runs = runs[~runs["final_status"].astype(str).str.startswith("error")]
    cyc = d[["run_id", "cycle", "best_known_after"]].dropna()
    return runs, cyc


def signals(runs: pd.DataFrame, cyc: pd.DataFrame, target: float) -> dict:
    m = cyc.merge(runs[["run_id", "n_gain"]], on="run_id")
    hit = (m[m["best_known_after"] >= target].groupby("run_id")["cycle"].min()
           .rename("hit_cycle"))
    r = runs.merge(hit, on="run_id", how="left")
    r["acq"] = r["n_gain"] * r["hit_cycle"]
    diffs = []
    for B in BUDGETS:
        y = (r["acq"] <= B).fillna(False).astype(float)
        t = r.assign(y=y)
        a = t[t["n_gain"] == 10].groupby(["n_start", "seed"], observed=True)["y"].mean()
        b = t[t["n_gain"] == 100].groupby(["n_start", "seed"], observed=True)["y"].mean()
        diffs.append(100 * float((a - b).dropna().mean()))
    xc = float("nan")
    for i in range(len(diffs) - 1):
        if diffs[i] > 0 >= diffs[i + 1]:
            xc = BUDGETS[i] + (BUDGETS[i + 1] - BUDGETS[i]) * diffs[i] / (diffs[i] - diffs[i + 1])
            break
    term = r.groupby("n_gain", observed=True)["success"].mean() * 100
    matched = (r.assign(y=(r["acq"] <= 400).fillna(False).astype(float))
               .groupby("n_gain", observed=True)["y"].mean() * 100)
    st, sm = float(term.max() - term.min()), float(matched.max() - matched.min())
    return {"diffs": diffs, "crossover": xc, "span_terminated": st,
            "span_matched": sm, "ratio": st / max(sm, 1e-9)}


def main() -> None:
    """main.
    
    Notes:
        - restrict the original to the same cells so the comparison is like for like
    """
    if not RERUN.exists():
        print(f"rerun not present at {RERUN}")
        return
    ro, co = load(ORIG)
    rr, cr = load(RERUN)
    print(f"original {len(ro):,} runs | MLDEx-env rerun {len(rr):,} runs")

    shared = sorted(set(ro["run_id"]) & set(rr["run_id"]))
    print(f"matched run_ids: {len(shared):,}")
    if not shared:
        print("no overlap -- cannot compare")
        return
    a = ro.set_index("run_id").loc[shared]
    b = rr.set_index("run_id").loc[shared]

    print("\n[1] run-level agreement")
    same = (a["success"].to_numpy() == b["success"].to_numpy())
    print(f"  identical success verdict: {100 * same.mean():.2f}% of {len(shared):,} runs")
    print(f"  original success rate {100 * a['success'].mean():.2f}%  "
          f"rerun {100 * b['success'].mean():.2f}%")

    print("\n[2] signal-level agreement (top 0.1% endpoint)")
    lib = pd.read_csv(S.ROOT / "Data" / "Protein_Gym_Datasets" / "GB1.csv",
                      usecols=["Norm_Score_1"])["Norm_Score_1"]
    tgt = float(np.percentile(lib, 99.9))
    so = signals(ro[ro["run_id"].isin(shared)], co, tgt)
    sr = signals(rr[rr["run_id"].isin(shared)], cr, tgt)
    print(f"  {'budget':>8s} {'original':>10s} {'MLDEx env':>10s}")
    for i, B in enumerate(BUDGETS):
        print(f"  {B:8d} {so['diffs'][i]:+10.2f} {sr['diffs'][i]:+10.2f}")
    print(f"  crossover      {so['crossover']:10.1f} {sr['crossover']:10.1f}")
    print(f"  convention x   {so['ratio']:10.1f} {sr['ratio']:10.1f}")

    print("\n[3] cell-level agreement")
    ka = a.groupby(["embedding", "model"], observed=True)["success"].mean()
    kb = b.groupby(["embedding", "model"], observed=True)["success"].mean()
    j = pd.concat([ka.rename("orig"), kb.rename("rerun")], axis=1).dropna()
    rho = float(j["orig"].corr(j["rerun"], method="spearman"))
    maxd = float((100 * (j["orig"] - j["rerun"]).abs()).max())
    print(f"  {len(j)} (representation x regressor) cells")
    print(f"  Spearman rho = {rho:+.4f}   max |difference| = {maxd:.2f} pp")

    out = {"n_matched": len(shared),
           "run_level_agreement_pct": round(100 * float(same.mean()), 2),
           "success_orig_pct": round(100 * float(a["success"].mean()), 2),
           "success_rerun_pct": round(100 * float(b["success"].mean()), 2),
           "crossover_orig": so["crossover"], "crossover_rerun": sr["crossover"],
           "ratio_orig": round(so["ratio"], 2), "ratio_rerun": round(sr["ratio"], 2),
           "cell_spearman": round(rho, 4), "cell_max_abs_diff_pp": round(maxd, 2)}
    j.reset_index().to_csv(T / "env_sensitivity_cells.csv", index=False)
    (T / "env_sensitivity_summary.json").write_text(json.dumps(out, indent=2, sort_keys=True))
    print("\nwrote 1 table + env_sensitivity_summary.json")


if __name__ == "__main__":
    main()
