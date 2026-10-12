# MLDEx - What machine-learning guidance buys, and how to pick a configuration that transfers
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""What machine-learning guidance buys, and how to pick a configuration that transfers.

Three quantities the rest of the pipeline does not compute, all of them positive results:

P1  Guidance premium. Landscape-balanced success against acquired assays for each
    acquisition rule, the budget each needs to reach a given success level, and the
    assay-equivalent saving of guidance over uniformly random screening. Random screening
    is also given its analytic expectation, 1-(1-p)^A for target density p, which is the
    benchmark a practitioner actually faces.

P2  Selection strategies. A benchmark is used by selecting a configuration from it, and the
    selection rule is a free choice. Under leave-one-landscape-out we compare five: pick the
    highest mean success (what a leaderboard invites), the best worst case, the best mean
    rank, the configuration most often in the top decile, and the cheapest among the
    last. The question is which selection rule produces a configuration that works on a
    landscape it was not selected on.

P3  How much of the achievable gain a fixed configuration recovers, against the per-landscape
    best (oracle) and the median configuration of the grid.

Outputs to results/derived/final/: P1_guidance_curves.csv, P1_guidance_summary.csv,
P2_selection_strategies.csv, P2_selection_picks.csv, P3_recovery.csv, positive_info.json.

Author: Raj
License: MIT
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mldex_final_tables import load  # noqa: E402

RNG = np.random.default_rng(20261009)
GRID = np.arange(10, 1001, 10)
QUANTILE = 0.10          # "top decile" for the frequency-of-excellence rule
CHEAP_CPU_H = 0.05


def success_at(d, A):
    """Share of runs that reached the primary target within A acquired assays."""
    reach = (d["first_acq"] <= A).astype(float)
    cens = ((d["success"] == 1) & (d["thr_prim"] > 0.95) & d["prim_cycle"].isna()
            & (d["n_cycles_used"] * d["n_gain"] <= A))
    reach[cens] = np.nan
    reach[d["n_gain"] * 40 < A] = np.nan
    return reach.mean()


def balanced_curve(d):
    return np.array([np.mean([success_at(x, A) for _, x in d.groupby("dataset")])
                     for A in GRID])


def first_budget(curve, level):
    i = np.argmax(curve >= level)
    return int(GRID[i]) if curve.max() >= level else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    info = {}

    runs, _ = load(a.runs)
    el = runs[~runs["prim_at_start"]].copy()
    thr = pd.read_csv(a.runs.replace(".parquet", "_thresholds.csv"), index_col=0)
    dens = (thr["n_prim_targets"] / thr["n_loaded"]).mean()
    info["target_density_mean"] = float(dens)

    # ---------------- P1 guidance premium
    curves = {acq: balanced_curve(el[el["acquisition"] == acq])
              for acq in ("greedy", "ei", "random")}
    curves["random_analytic"] = 1 - (1 - dens) ** GRID
    pd.DataFrame({"budget": GRID, **{k: v for k, v in curves.items()}}).to_csv(
        f"{a.out}/P1_guidance_curves.csv", index=False)

    rows = []
    for lvl in (0.3, 0.5, 0.7, 0.9):
        rows.append(dict(level=lvl, **{f"assays_{k}": first_budget(v, lvl)
                                       for k, v in curves.items()}))
    S = pd.DataFrame(rows)
    S.to_csv(f"{a.out}/P1_guidance_summary.csv", index=False)
    g, rd = curves["greedy"], curves["random"]
    for A in (100, 200, 400):
        i = list(GRID).index(A)
        info[f"greedy_at_{A}"] = float(g[i])
        info[f"random_at_{A}"] = float(rd[i])
        info[f"fold_at_{A}"] = float(g[i] / rd[i])
    i100 = list(GRID).index(100)
    j = first_budget(rd, g[i100])
    info["random_budget_matching_greedy100"] = j
    info["assay_saving_fold"] = float(j / 100) if j else None
    info["greedy_budget_50"] = first_budget(g, 0.5)
    info["random_budget_50"] = first_budget(rd, 0.5)

    # per-landscape fold at 400, and the unanimity statement
    t = el.groupby(["dataset", "acquisition"])["prim_at_400"].mean().unstack()
    t["fold"] = t["greedy"] / t["random"]
    t.to_csv(f"{a.out}/P1_guidance_by_library.csv")
    info["guidance_libs_greedy_beats_random"] = int((t["greedy"] > t["random"]).sum())
    info["guidance_fold_median"] = float(t["fold"].median())
    info["guidance_fold_min"] = float(t["fold"].min())
    info["guidance_fold_max"] = float(t["fold"].max())

    # ---------------- P2 selection strategies, P3 recovery
    gr = el[(el["acquisition"] == "greedy") & (el["embedding"] != "esmc_600m")].copy()
    gr["combo"] = gr["embedding"] + "+" + gr["model"]
    cost = runs.groupby(["embedding", "model"])["wall_s"].mean() / 3600
    cost.index = [f"{e}+{m}" for e, m in cost.index]

    strat_rows, pick_rows, rec_rows = [], [], []
    for ep, tag in (("prim_at_100", 100), ("prim_at_400", 400)):
        per = gr.groupby(["combo", "dataset"])[ep].mean().unstack()
        n = len(per)
        rk = per.rank(ascending=False)
        cheap = [c for c in per.index if cost.get(c, 9) <= CHEAP_CPU_H]
        strategies = {
            "highest mean success": lambda tr, rkt: tr.mean(axis=1).idxmax(),
            "best worst case": lambda tr, rkt: tr.min(axis=1).idxmax(),
            "best mean rank": lambda tr, rkt: rkt.mean(axis=1).idxmin(),
            "most often in top decile": lambda tr, rkt: (rkt <= n * QUANTILE).sum(axis=1).idxmax(),
            "most often in top decile, cheap only":
                lambda tr, rkt: (rkt <= n * QUANTILE).sum(axis=1)[cheap].idxmax(),
        }
        oracle = per.max().mean()
        median_combo = per.median().mean()
        for name, f in strategies.items():
            ranks, succ, picks = [], [], []
            for h in per.columns:
                tr = per.drop(columns=h)
                pick = f(tr, rk.drop(columns=h))
                picks.append(pick)
                ranks.append(float(per[h].rank(ascending=False)[pick]))
                succ.append(float(per[h][pick]))
            ranks, succ = np.array(ranks), np.array(succ)
            strat_rows.append(dict(
                budget=tag, strategy=name, n_combos=n, median_rank=float(np.median(ranks)),
                top_decile=int((ranks <= n * QUANTILE).sum()), bottom_half=int((ranks > n / 2).sum()),
                mean_success=float(succ.mean()), vs_median_pp=float(100 * (succ.mean() - median_combo)),
                recovery=float((succ.mean() - median_combo) / (oracle - median_combo)),
                n_distinct_picks=int(len(set(picks))),
                modal_pick=pd.Series(picks).value_counts().index[0],
                modal_pick_n=int(pd.Series(picks).value_counts().iloc[0]),
                modal_pick_cost=float(cost.get(pd.Series(picks).value_counts().index[0], np.nan))))
            for h, p, rr in zip(per.columns, picks, ranks):
                pick_rows.append(dict(budget=tag, strategy=name, held_out=h, pick=p, rank=rr))
        rec_rows.append(dict(budget=tag, oracle=oracle, median_combo=median_combo,
                             worst_combo=per.min().mean(), n_combos=n))
        # the configuration the frequency rule selects on all 16 landscapes
        best = (rk <= n * QUANTILE).sum(axis=1).idxmax()
        info[f"freq_pick_{tag}"] = best
        info[f"freq_pick_{tag}_cost"] = float(cost.get(best, np.nan))
        info[f"freq_pick_{tag}_success"] = float(per.loc[best].mean())
        info[f"freq_pick_{tag}_rank_median"] = float(rk.loc[best].median())
        info[f"freq_pick_{tag}_rank_worst"] = float(rk.loc[best].max())
        info[f"oracle_{tag}"] = float(oracle)
        info[f"median_combo_{tag}"] = float(median_combo)

    pd.DataFrame(strat_rows).to_csv(f"{a.out}/P2_selection_strategies.csv", index=False)
    pd.DataFrame(pick_rows).to_csv(f"{a.out}/P2_selection_picks.csv", index=False)
    pd.DataFrame(rec_rows).to_csv(f"{a.out}/P3_recovery.csv", index=False)
    with open(f"{a.out}/positive_info.json", "w") as fh:
        json.dump(info, fh, indent=2, default=float)
    print(pd.DataFrame(strat_rows)[["budget", "strategy", "median_rank", "top_decile",
                                    "mean_success", "recovery", "n_distinct_picks",
                                    "modal_pick"]].round(3).to_string(index=False))
    print(json.dumps({k: v for k, v in info.items() if "fold" in k or "budget" in k or "freq" in k},
                     indent=2, default=float))


if __name__ == "__main__":
    main()
