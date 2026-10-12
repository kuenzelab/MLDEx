# MLDEx - Reduce MLDEx cycle logs to one row per run, with both pre-registered endpoints
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Reduce MLDEx cycle logs to one row per run, with both pre-registered endpoints.

Reads every historical (`mldex_master*.csv`) and Leipzig (`mldex_remaining.shard*.csv`) cycle
log, keeps each run once, and derives from its trajectory:

- ``sec_final``      secondary endpoint (0.95 of library maximum) as the run terminated;
                     identical to the logged ``success`` flag.
- ``prim_final``     primary endpoint (top 0.1 percentile of the library) reached at any cycle,
                     including by the starting set. NaN where the run stopped on the secondary
                     target before reaching a primary threshold that lies above it (censored).
- ``prim_at_start``  the starting set already held a primary-endpoint target (the seed draw
                     excludes only variants at or above 0.95, so this is possible).
- ``sec_at_A`` / ``prim_at_A`` for A in BUDGETS acquired assays (matched budget), NaN where
                     the arm cannot reach A within the 40-cycle cap or the run was censored.

The percentile threshold is the score of the ceil(N/1000)-th best variant of the library as
the campaign loaded it (`load_dataset`), so it matches the trajectory's own scale.

Usage:
    PYTHONPATH=src python tools/mldex_reduce.py --in results/analysis_input \
        --out results/derived/mldex_runs.parquet

Author: Raj
License: MIT
"""
import argparse
import glob
import math
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

FACTORS = ["dataset", "embedding", "model", "n_start", "n_gain", "acquisition", "seed"]
RUN_COLS = FACTORS + ["start", "run_id", "success", "n_cycles_used", "best_score",
                      "final_status", "wall_s", "n_library"]
CYC_COLS = ["cycle", "best_known_before", "best_known_after", "pool_spearman"]
BUDGETS = (100, 200, 400)
N_CYCLES = 40
R_TOP = 0.95


def primary_thresholds(datasets):
    from mldex.simulation.data import load_dataset
    thr = {}
    for ds in datasets:
        y = np.sort(load_dataset(ds)["Norm_Score_1"].to_numpy())[::-1]
        k = math.ceil(len(y) / 1000)
        thr[ds] = {"thr_prim": float(y[k - 1]), "n_prim_targets": int((y >= y[k - 1]).sum()),
                   "n_sec_targets": int((y >= R_TOP * y[0]).sum()), "n_loaded": len(y)}
    return thr


def reduce_file(path, thr):
    try:
        df = pd.read_csv(path, usecols=RUN_COLS + CYC_COLS, on_bad_lines="skip",
                         engine="pyarrow" if os.path.getsize(path) > 0 else "c")
    except Exception as e:  # a torn trailing line from a live writer
        df = pd.read_csv(path, usecols=RUN_COLS + CYC_COLS, on_bad_lines="skip")
    if df.empty:
        return pd.DataFrame()
    df = df.dropna(subset=["run_id", "cycle", "best_known_after"])
    df["cycle"] = df["cycle"].astype(int)
    df = df.sort_values(["run_id", "cycle"], kind="stable")
    df = df.drop_duplicates(["run_id", "cycle"], keep="first")
    g = df.groupby("run_id", sort=False)
    runs = g[RUN_COLS].head(1).set_index("run_id")
    runs["n_rows"] = g.size()
    runs["start_best"] = g["best_known_before"].first()
    runs["best_final"] = g["best_known_after"].max()
    runs["spearman_c1"] = g["pool_spearman"].first()
    runs["source"] = os.path.basename(path)

    t = runs["dataset"].map(lambda d: thr[d]["thr_prim"])
    runs["thr_prim"] = t
    df = df.join(t.rename("thr"), on="run_id")
    hit = df[df["best_known_after"] >= df["thr"]]
    first_hit = hit.groupby("run_id")["cycle"].min()
    runs["prim_cycle"] = first_hit
    runs["prim_at_start"] = runs["start_best"] >= t
    runs.loc[runs["prim_at_start"], "prim_cycle"] = 0
    reached = runs["prim_cycle"].notna()
    # stopped on the secondary target with the primary threshold still above it -> unknown
    censored = (~reached) & (runs["success"] == 1) & (t > R_TOP)
    runs["prim_final"] = reached.astype(float)
    runs.loc[censored, "prim_final"] = np.nan
    runs["sec_final"] = runs["success"].astype(float)

    df["acquired"] = df["cycle"] * df["n_gain"]
    for A in BUDGETS:
        best = df[df["acquired"] <= A].groupby("run_id")["best_known_after"].max()
        best = pd.concat([best.reindex(runs.index), runs["start_best"]], axis=1).max(axis=1)
        reachable = runs["n_gain"] * N_CYCLES >= A
        sec = (best >= R_TOP).astype(float)
        prim = (best >= t).astype(float)
        # a run that stopped on the secondary target before A never shows the primary one
        stopped_sec = (runs["success"] == 1) & (runs["n_cycles_used"] * runs["n_gain"] <= A)
        prim[stopped_sec & (best < t) & (t > R_TOP)] = np.nan
        sec[~reachable] = np.nan
        prim[~reachable] = np.nan
        runs[f"sec_at_{A}"] = sec
        runs[f"prim_at_{A}"] = prim
    return runs.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-jobs", type=int, default=16)
    args = ap.parse_args()

    files = sorted(glob.glob(f"{args.inp}/historical/mldex_master*.csv")) + \
        sorted(glob.glob(f"{args.inp}/leipzig/mldex_remaining.shard*.csv"))
    datasets = ["AAV2", "BLAT", "GB1", "GB1pairs", "GCN4", "GFP", "GRB2", "HIS7", "PABP",
                "PARD3", "PARD3b", "PHOT", "RASK", "STAB1", "STAB2", "YAP1"]
    thr = primary_thresholds(datasets)
    parts = Parallel(n_jobs=args.n_jobs, verbose=0)(delayed(reduce_file)(f, thr) for f in files)
    runs = pd.concat([p for p in parts if len(p)], ignore_index=True)
    n_raw = len(runs)
    # A run can sit in a parent shard and in a salvage/sub-shard copy; keep the most
    # complete record (most cycle rows), which is identical where both are whole.
    runs = runs.sort_values(["run_id", "n_rows"], ascending=[True, False])
    runs = runs.drop_duplicates("run_id", keep="first")
    runs["incomplete"] = runs["n_rows"] < runs["n_cycles_used"] - 1
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    runs.to_parquet(args.out, index=False)
    pd.DataFrame(thr).T.rename_axis("dataset").to_csv(
        args.out.replace(".parquet", "_thresholds.csv"))
    print(f"files={len(files)} run_records={n_raw} unique_runs={len(runs)} "
          f"incomplete={int(runs['incomplete'].sum())}")
    print(pd.DataFrame(thr).T)


if __name__ == "__main__":
    main()
