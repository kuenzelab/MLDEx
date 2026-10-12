# MLDEx - Does the batch-size result survive removing the cycle-defined plateau rule?
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Does the batch-size result survive removing the cycle-defined plateau rule?

In the main corpus the stopping rule is ten cycles without improvement, which is 100 assays of
patience at a batch of 10 and 1,000 at a batch of 100. The batch-size contrast past 100
acquired assays is therefore confounded: a small-batch campaign can stop while a large-batch
campaign is still running. This reads the patience-free arm (``n_cancel = 40``, every campaign
run to exactly 400 acquired assays, 4,608 campaigns) and recomputes the contrast with the
confound removed.

Scope of the arm: 16 landscapes, n_start = 100, 4 representations, 3 regression models,
2 acquisition rules, 3 seeds, batches of 10/20/50/100.

Outputs to results/derived/final/: PAT_success_by_budget.csv, PAT_contrasts.csv,
PAT_vs_main.csv, patience_info.json.
"""
import argparse
import glob
import json
import os

import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

RNG = np.random.default_rng(20261009)
NBOOT = 2000
BUDGETS = (100, 200, 300, 400)

def load_patience(d):
    """Cycle logs -> one row per campaign, with the assay budget each target was reached at."""
    f = sorted(glob.glob(os.path.join(d, "*.csv")))
    if not f:
        raise SystemExit(f"no patience CSVs under {d}")
    cyc = pd.concat([pd.read_csv(p) for p in f], ignore_index=True)
    cyc = cyc.sort_values(["run_id", "cycle"])
    cyc["assays"] = cyc["cycle"] * cyc["n_gain"]

    keys = ["run_id", "dataset", "embedding", "model", "n_start", "n_gain", "acquisition",
            "seed", "final_status", "library_max", "n_library"]
    runs = cyc.groupby("run_id", as_index=False).last()[keys]
    thr = cyc.groupby("dataset")["best_true_remaining"].max()
    runs = runs.join(thr.rename("ignore"), on="dataset").drop(columns="ignore")

    hit = {}
    for b in BUDGETS:
        ok = cyc[cyc["assays"] <= b]
        best = ok.groupby("run_id")["best_known_after"].max()
        hit[b] = best
    for b in BUDGETS:
        runs[f"best_at_{b}"] = runs["run_id"].map(hit[b])
    return runs, cyc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patience", required=True, help="directory of patience_g*.csv")
    ap.add_argument("--runs", required=True, help="main-corpus run-level parquet")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    info = {}

    runs, cyc = load_patience(a.patience)
    n_designed = len(runs)
    runs = runs[~runs["final_status"].astype(str).str.startswith("error")].copy()
    info["n_designed"] = int(n_designed)
    info["n_campaigns"] = int(len(runs))
    info["n_dropped_error"] = int(n_designed - len(runs))

    main = pd.read_parquet(a.runs, columns=["dataset", "thr_prim", "prim_at_start", "n_gain",
                                            "n_start", "acquisition", "prim_at_100",
                                            "prim_at_200", "prim_at_400", "embedding", "model"])
    thr = main.groupby("dataset")["thr_prim"].first()
    runs["thr_prim"] = runs["dataset"].map(thr)
    miss = runs["thr_prim"].isna().sum()
    if miss:
        raise SystemExit(f"{miss} campaigns have no primary threshold")

    for b in BUDGETS:
        runs[f"prim_at_{b}"] = (runs[f"best_at_{b}"] >= runs["thr_prim"]).astype(float)
    runs["prim_at_start"] = (runs["best_at_100"].notna()
                             & (runs.groupby("run_id")["best_at_100"].transform("first") >= 0)
                             & False)
    first = cyc.sort_values("cycle").groupby("run_id")["best_known_before"].first()
    runs["start_best"] = runs["run_id"].map(first)
    runs["prim_at_start"] = (runs["start_best"] >= runs["thr_prim"]).astype(bool)
    el = runs[~runs["prim_at_start"]].copy()
    info["n_excluded_start"] = int(runs["prim_at_start"].sum())
    info["n_analysed"] = int(len(el))

    rows = []
    for b in BUDGETS:
        per = el.groupby(["n_gain", "dataset"])[f"prim_at_{b}"].mean().unstack()
        for g in sorted(el["n_gain"].unique()):
            rows.append(dict(budget=b, n_gain=int(g), success=float(per.loc[g].mean()),
                             n_libs=int(per.loc[g].notna().sum())))
    S = pd.DataFrame(rows)
    S.to_csv(f"{a.out}/PAT_success_by_budget.csv", index=False)

    out = []
    for b in BUDGETS:
        per = el.groupby(["dataset", "n_gain"])[f"prim_at_{b}"].mean().unstack()
        if not {10, 100}.issubset(per.columns):
            continue
        d = (per[10] - per[100]).dropna()
        boot = [np.mean(RNG.choice(d.values, len(d), replace=True)) for _ in range(NBOOT)]
        out.append(dict(budget=b, diff_pp=100 * d.mean(),
                        lo_pp=100 * np.percentile(boot, 2.5),
                        hi_pp=100 * np.percentile(boot, 97.5),
                        libs_favour_small=int((d > 0).sum()), n_libs=int(len(d))))
    C = pd.DataFrame(out)
    C.to_csv(f"{a.out}/PAT_contrasts.csv", index=False)

    sub = main[(main["n_start"] == 100) & (~main["prim_at_start"])
               & (main["embedding"].isin(el["embedding"].unique()))
               & (main["model"].isin(el["model"].unique()))
               & (main["acquisition"].isin(el["acquisition"].unique()))]
    cmp_rows = []
    for b, col in ((100, "prim_at_100"), (200, "prim_at_200"), (400, "prim_at_400")):
        per = sub.groupby(["dataset", "n_gain"])[col].mean().unstack()
        if not {10, 100}.issubset(per.columns):
            continue
        d = (per[10] - per[100]).dropna()
        pat = C[C["budget"] == b]
        cmp_rows.append(dict(budget=b, main_diff_pp=100 * d.mean(),
                             main_libs_favour_small=int((d > 0).sum()), main_n_libs=int(len(d)),
                             patience_free_diff_pp=float(pat["diff_pp"].iloc[0]) if len(pat) else np.nan,
                             patience_free_libs_favour_small=int(pat["libs_favour_small"].iloc[0]) if len(pat) else -1,
                             patience_free_n_libs=int(pat["n_libs"].iloc[0]) if len(pat) else -1))
    M = pd.DataFrame(cmp_rows)
    M.to_csv(f"{a.out}/PAT_vs_main.csv", index=False)

    cross = None
    for i in range(len(C) - 1):
        if C["diff_pp"].iloc[i] >= 0 > C["diff_pp"].iloc[i + 1]:
            x0, x1 = C["budget"].iloc[i], C["budget"].iloc[i + 1]
            y0, y1 = C["diff_pp"].iloc[i], C["diff_pp"].iloc[i + 1]
            cross = x0 + (x1 - x0) * y0 / (y0 - y1)
    if cross is not None:
        info["crossover_assays"] = float(cross)

    with open(f"{a.out}/patience_info.json", "w") as fh:
        json.dump(info, fh, indent=2, default=float)
    print(json.dumps(info, indent=2))
    print("\nlandscape-balanced success (%), patience-free arm")
    print(S.pivot(index="budget", columns="n_gain", values="success").mul(100).round(1).to_string())
    print("\nbatch 10 minus batch 100 (pp)")
    print(C.round(2).to_string(index=False))
    print("\nsame contrast, main corpus vs patience-free, matched cells")
    print(M.round(2).to_string(index=False))

if __name__ == "__main__":
    main()
