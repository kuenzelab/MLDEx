#!/usr/bin/env python3
# MLDEx - Supplementary analyses referenced from the manuscript
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Supplementary analyses referenced from the manuscript.

Three quantities the main text points at but does not itself compute:

  Note S1  why the variational GLMM did not converge. The proposed explanation was rank
           deficiency in the design. It is not: the design matrix is full rank. What the
           data contain is quasi-complete separation confined to the random arm, whose
           outcome is degenerate in almost every cell. Both facts are computed here.

  Note S2  the zero-shot population caveat. Nothing new to compute; the numbers come from
           esm1v_zeroshot_baseline.csv and are already injected.

  Table S8 censoring sensitivity. 459 runs ended on the wall-clock limit. The top-15
           comparison is repeated with those runs treated as failures (the convention used
           throughout), excluded, and treated as successes.

No new simulation. Everything reads the existing run log.

Notes:
    - Note S1 — why the GLMM did not converge
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

warnings.filterwarnings("ignore")
T = S.TABLES
SI = S.TAB_SI
CLUSTER = ["dataset", "n_start", "n_gain", "seed"]


def save(df, name, si=True):
    df.to_csv(T / name, index=False)
    if si:
        df.to_csv(SI / name, index=False)
    print(f"  wrote {name:<44} {len(df):>6,} rows")
    return df


def note_s1(runs: pd.DataFrame) -> dict:
    """note_s1.
    
    Notes:
        - coarser: whole (library, n_start, n_gain, seed) cells with one outcome
    """
    import patsy

    print("=" * 78)
    print("NOTE S1  design rank and separation")
    print("=" * 78)
    d = runs.copy()
    d["representation"] = pd.Categorical(
        d["embedding"], categories=["one_hot"] + [e for e in S.EMBEDDINGS if e != "one_hot"])
    d["regressor"] = pd.Categorical(
        d["model"], categories=["linear"] + [m for m in S.MODELS if m != "linear"])
    d["acq"] = pd.Categorical(d["acquisition"], categories=S.ACQUISITIONS)
    d["ngain"] = pd.Categorical(d["n_gain"], categories=S.N_GAIN)
    d["nstart"] = pd.Categorical(d["n_start"], categories=S.N_START_PRIMARY)
    f = ("~ C(representation) + C(regressor) + C(acq) + C(ngain) + C(nstart) "
         "+ C(dataset)")
    X = np.asarray(patsy.dmatrix(f, d, return_type="dataframe"))
    rank = int(np.linalg.matrix_rank(X))
    cols = int(X.shape[1])
    cond = float(np.linalg.cond(X.T @ X) ** 0.5)
    print(f"  design matrix: {X.shape[0]:,} x {cols}, rank {rank}, "
          f"condition number {cond:.1f}")
    print(f"  full rank: {rank == cols}")

    rows = []
    for a in S.ACQUISITIONS:
        g = d[d["acquisition"] == a].groupby(CLUSTER + ["embedding", "model"],
                                             observed=True)["success"]
        n_cells = int(g.ngroups)
        mean = g.mean()
        const = int(((mean == 0) | (mean == 1)).sum())
        gc = d[d["acquisition"] == a].groupby(CLUSTER, observed=True)["success"].mean()
        const_clu = int(((gc == 0) | (gc == 1)).sum())
        rows.append({"acquisition": a, "n_cells": n_cells,
                     "n_cells_constant_outcome": const,
                     "frac_cells_constant_outcome": const / n_cells,
                     "n_clusters": int(len(gc)),
                     "n_clusters_constant_outcome": const_clu,
                     "frac_clusters_constant_outcome": const_clu / len(gc)})
    sep = save(pd.DataFrame(rows), "si_separation_by_acquisition.csv")
    print("\n  outcome degeneracy by arm:")
    for r in sep.itertuples():
        print(f"    {r.acquisition:8s} {100*r.frac_clusters_constant_outcome:5.1f}% of "
              f"{r.n_clusters} clusters have a constant outcome")

    ran = sep[sep["acquisition"] == "random"].iloc[0]
    return {"si_design_rank": rank, "si_design_cols": cols, "si_design_cond": cond,
            "si_design_full_rank": bool(rank == cols),
            "si_random_const_cluster_pct": 100 * float(ran.frac_clusters_constant_outcome)}


def table_s8(runs_all: pd.DataFrame) -> dict:
    print("\n" + "=" * 78)
    print("TABLE S8  censoring sensitivity for the leading combinations")
    print("=" * 78)
    g = runs_all[runs_all["acquisition"] == "greedy"].copy()
    g["combo"] = g["embedding"].astype(str) + " x " + g["model"].astype(str)
    cens = g["final_status"].astype(str).eq("timeout")
    print(f"  wall-clock terminations in the greedy arm: {int(cens.sum()):,}")

    base = g.groupby("combo", observed=True)["success"].mean().sort_values(ascending=False)
    top = list(base.head(15).index)

    rows = []
    for c in top:
        sub = g[g["combo"] == c]
        k = sub["final_status"].astype(str).eq("timeout")
        as_fail = float(sub["success"].mean())
        excl = float(sub.loc[~k, "success"].mean()) if (~k).any() else np.nan
        as_succ = float(np.where(k, 1, sub["success"]).mean())
        rows.append({"combo": c, "n_runs": int(len(sub)), "n_censored": int(k.sum()),
                     "success_censored_as_failure": as_fail,
                     "success_censored_excluded": excl,
                     "success_censored_as_success": as_succ,
                     "max_swing_pp": 100 * (as_succ - as_fail)})
    t = save(pd.DataFrame(rows), "si_censoring_sensitivity_top15.csv")
    swing = float(t["max_swing_pp"].max())
    o1 = list(t.sort_values("success_censored_as_failure", ascending=False)["combo"])
    o2 = list(t.sort_values("success_censored_as_success", ascending=False)["combo"])
    from scipy import stats as sps
    tau = float(sps.kendalltau([o1.index(c) for c in top],
                               [o2.index(c) for c in top]).statistic)
    print(f"  largest swing across conventions: {swing:.2f} pp")
    print(f"  Kendall tau between the two orderings: {tau:.3f}")
    return {"si_censoring_max_swing_pp": swing, "si_censoring_kendall_tau": tau,
            "si_censoring_greedy_n": int(cens.sum())}


def si_copies(runs: pd.DataFrame) -> None:
    print("\n" + "=" * 78)
    print("SI TABLE COPIES")
    print("=" * 78)
    a = (runs.groupby(["dataset", "acquisition"], observed=True)["success"]
             .agg(n_runs="size", n_success="sum").reset_index())
    a["success_ratio"] = a["n_success"] / a["n_runs"]
    save(a, "si_success_by_library_acquisition.csv")
    r = pd.read_csv(T / "acquisition_by_regressor.csv")
    r.to_csv(SI / "acquisition_by_regressor.csv", index=False)
    print("  wrote acquisition_by_regressor.csv to the SI table directory")


def main() -> int:
    runs = S.load_runs()
    runs_all = S.load_runs()
    out = {}
    out.update(note_s1(runs))
    out.update(table_s8(runs_all))
    si_copies(runs)
    S.write_numbers(population="block", update=out)
    print(f"\n{len(out)} results written to numbers.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
