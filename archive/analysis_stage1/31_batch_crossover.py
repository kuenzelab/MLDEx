#!/usr/bin/env python3
# MLDEx - The batch-size contrast changes sign with the acquisition budget
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""The batch-size contrast changes sign with the acquisition budget.

This study previously reported that the smallest batch finishes below the largest on every
library, measured at n_start + 400 acquired assays. Two published results disagree with
that direction, both at matched budget: ODBO (arXiv:2205.09548) finds q = 1 better than
q = 5 and q = 10 "at the same total number of selected observations", and BO-EVO
(Brief Bioinform 24(1):bbac570) finds that at a fixed total sample budget "the maximum and
mean fitness ... deteriorated with increasing batch sizes and decreasing iteration numbers".

Neither is a contradiction. The contrast reverses below roughly 200 acquired assays: the
smallest batch wins in the low-budget regime those studies occupy and loses in the higher
one this study reported. What was presented as a direction is a crossover, and the budget at
which it happens is measured here rather than asserted.

Success is read off the per-cycle trajectory at each budget, so a single run contributes to
every budget it survived to, and the contrast is paired within (library, n_start, seed) --
the unit that holds everything except the batch size fixed.

No new simulation. Reads results/derived/{runs,cycles}.parquet.

Notes:
    - Budgets must be whole multiples of BOTH batch sizes, or the comparison is rigged:
      at a
    - budget below 100 the n_gain = 100 arm has completed no cycle at all and cannot
      have
    - succeeded, which manufactures a small-batch advantage out of integer arithmetic. A
      grid
    - of multiples of 100 puts both arms on an exact cycle boundary. 400 is the ceiling
      because
    - n_gain = 10 can spend at most 40 x 10 = 400 within the cycle cap.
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
RNG = np.random.default_rng(20260806)
NBOOT = 2000
PAIR = ["dataset", "n_start", "seed"]
BUDGETS = [100, 200, 300, 400]


def _load() -> pd.DataFrame:
    r = pd.read_parquet(S.ROOT / "results" / "derived" / "runs.parquet")
    r = r[r["n_start"] <= S.PRIMARY_NSTART_MAX].copy()
    c = pd.read_parquet(S.ROOT / "results" / "derived" / "cycles.parquet",
                        columns=["run_id", "cycle", "best_known_after"])
    m = c.merge(r[["run_id", "target"]], on="run_id")
    hit = (m[m["best_known_after"] >= m["target"]]
           .groupby("run_id")["cycle"].min().rename("hit_cycle"))
    r = r.merge(hit, on="run_id", how="left")
    r["acq_to_win"] = r["n_gain"] * r["hit_cycle"]
    return r


def _paired(d: pd.DataFrame, budget: int, lo: int, hi: int) -> np.ndarray:
    """Per-cluster difference in success, small batch minus large, at one budget."""
    w = (d["acq_to_win"] <= budget).fillna(False).astype(float)
    t = d.assign(win=w)
    a = t[t["n_gain"] == lo].groupby(PAIR, observed=True)["win"].mean()
    b = t[t["n_gain"] == hi].groupby(PAIR, observed=True)["win"].mean()
    return 100 * (a - b).dropna().to_numpy()


def curve(d: pd.DataFrame, lo: int = 10, hi: int = 100) -> pd.DataFrame:
    rows = []
    for scope in ["pooled"] + list(S.DATASET_ORDER):
        s = d if scope == "pooled" else d[d["dataset"] == scope]
        for B in BUDGETS:
            dd = _paired(s, B, lo, hi)
            if len(dd) < 3:
                continue
            dr = np.array([dd[RNG.integers(0, len(dd), len(dd))].mean()
                           for _ in range(NBOOT)])
            rows.append({"scope": scope, "budget": B, "n_clusters": len(dd),
                         "diff_pp": float(dd.mean()),
                         "ci_lo": float(np.percentile(dr, 2.5)),
                         "ci_hi": float(np.percentile(dr, 97.5)),
                         "excludes_zero": bool(np.percentile(dr, 2.5) > 0
                                               or np.percentile(dr, 97.5) < 0)})
    return pd.DataFrame(rows)


def crossover(C: pd.DataFrame) -> pd.DataFrame:
    """Budget at which the paired difference passes through zero, by linear interpolation."""
    rows = []
    for scope, g in C.groupby("scope", observed=True):
        g = g.sort_values("budget")
        x, y = g["budget"].to_numpy(float), g["diff_pp"].to_numpy()
        xc = np.nan
        for i in range(len(y) - 1):
            if y[i] > 0 >= y[i + 1]:
                xc = x[i] + (x[i + 1] - x[i]) * y[i] / (y[i] - y[i + 1])
                break
        rows.append({"scope": scope, "crossover_assays": xc,
                     "diff_at_min_budget": y[0], "diff_at_max_budget": y[-1],
                     "sign_changes": bool(np.nanmin(y) < 0 < np.nanmax(y))})
    return pd.DataFrame(rows)


def main() -> None:
    d = _load()
    print(f"batch crossover on {len(d):,} runs")
    C = curve(d)
    X = crossover(C)

    print("\npaired difference, n_gain 10 minus 100 (positive = small batch better)")
    piv = C.pivot(index="scope", columns="budget", values="diff_pp")
    print(piv.round(1).to_string())
    print("\ncrossover budget (acquired assays):")
    for r in X.itertuples():
        print(f"  {r.scope:7s} {r.crossover_assays:6.0f}   "
              f"{r.diff_at_min_budget:+5.1f} at {BUDGETS[0]}  ->  "
              f"{r.diff_at_max_budget:+6.1f} at {BUDGETS[-1]}"
              f"{'   SIGN CHANGES' if r.sign_changes else ''}")

    C.to_csv(T / "batch_crossover_curve.csv", index=False)
    X.to_csv(T / "batch_crossover_points.csv", index=False)
    xp = X.set_index("scope")
    macros = {
        "xover_pooled": round(float(xp.loc["pooled", "crossover_assays"]), 0),
        "xover_min": round(float(np.nanmin(xp.drop("pooled")["crossover_assays"])), 0),
        "xover_max": round(float(np.nanmax(xp.drop("pooled")["crossover_assays"])), 0),
        "xover_n_libs_changing": int(xp.drop("pooled")["sign_changes"].sum()),
        "xover_low_budget": BUDGETS[0],
        "xover_high_budget": BUDGETS[-1],
        "xover_diff_low_pooled": round(float(xp.loc["pooled", "diff_at_min_budget"]), 1),
        "xover_diff_high_pooled": round(float(xp.loc["pooled", "diff_at_max_budget"]), 1),
    }
    (T / "batch_crossover_summary.json").write_text(json.dumps(macros, indent=2,
                                                              sort_keys=True))
    print(f"\nwrote 2 tables + batch_crossover_summary.json ({len(macros)} values)")


if __name__ == "__main__":
    main()
