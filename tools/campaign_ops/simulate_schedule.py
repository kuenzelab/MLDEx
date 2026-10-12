# MLDEx - Where the cores go idle, and what ordering fixes it
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Where the cores go idle, and what ordering fixes it.

A grid of 580,608 runs whose individual costs span three orders of magnitude does not keep a
machine busy by itself. Two distinct failures produce idle cores and they need different
fixes:

*Dispatch starvation.* joblib hands each worker a batch and pre-dispatches the queue, so once
the queue is drained the workers that finish early have nothing to take. Measured on this
project at 2 of 10 workers busy, 19% of available core-hours used. Fixed by
MLDEX_BATCH_SIZE=1, and that fix is already in.

*The tail.* Even with perfect dispatch, the last tasks to start determine when everything
ends. If a 40-minute XGBoost run is picked up when only it and a few others remain, every
other core idles until it finishes. This is the classic makespan problem and the classic fix
is Longest Processing Time first: sort by predicted cost descending, so the expensive work
starts while there is still cheap work left to backfill with. LPT is guaranteed within 4/3 of
optimal for identical machines, and in practice much closer.

The tension is cache locality. The runner currently orders by (dataset, embedding) so each
worker reuses a loaded matrix instead of re-reading it -- on PHOT-scale libraries that is
hundreds of megabytes per reload. Pure LPT interleaves libraries and destroys it. Both are
simulated here, plus a hybrid that keeps matrix grouping and applies LPT inside and across
groups, so the choice is made on numbers rather than on which effect is easier to imagine.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


def predicted_costs(runs_parquet: Path, covariates: Path, multipliers: Path) -> pd.DataFrame:
    """One row per (library, representation, regressor) cell block with a predicted second."""
    r = pd.read_parquet(runs_parquet)
    r = r[r["n_start"] <= 1000]
    per = (r.groupby(["dataset", "model"], observed=True)
             .agg(mean_s=("wall_s", "mean"), size=("n_library", "max")).reset_index())
    fits = {}
    for m, g in per.groupby("model", observed=True):
        if len(g) >= 3:
            b, a = np.polyfit(np.log10(g["size"]), np.log10(g["mean_s"]), 1)
            fits[m] = (a, b)
    mult = json.loads(Path(multipliers).read_text()) if Path(multipliers).exists() else {}
    cov = pd.read_csv(covariates)[["library", "size"]]
    grid = yaml.safe_load((ROOT / "config" / "factors.yaml").read_text())["design"]
    n_repr = grid["representations"]
    reps = grid["n_start"] and (len(grid["n_start"]) * len(grid["n_gain"])
                                * len(grid["acquisitions"]) * len(grid["seeds"]))
    rows = []
    for _, lib in cov.iterrows():
        for m, (a, b) in fits.items():
            s = 10 ** (a + b * np.log10(lib["size"])) * mult.get(m, 1.0)
            for rep in range(n_repr):
                rows.append({"library": lib["library"], "model": m, "repr": rep,
                             "n_tasks": reps, "seconds": s})
    return pd.DataFrame(rows)


def expand(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Explode cell blocks into individual task costs and a matrix-group id."""
    cost = np.repeat(df["seconds"].to_numpy(float), df["n_tasks"].to_numpy(int))
    gid = pd.factorize(df["library"].astype(str) + "|" + df["repr"].astype(str))[0]
    group = np.repeat(gid, df["n_tasks"].to_numpy(int))
    return cost, group


def makespan(cost: np.ndarray, cores: int) -> tuple[float, float]:
    """Greedy list scheduling in the given order; returns (makespan_s, utilisation)."""
    heap = np.zeros(cores)
    for c in cost:
        i = int(np.argmin(heap))
        heap[i] += c
    ms = float(heap.max())
    return ms, float(cost.sum() / (ms * cores))


def order_current(cost, group):
    idx = np.lexsort((np.arange(len(cost)), group))
    return cost[idx]


def order_lpt(cost, group):
    return cost[np.argsort(-cost)]


def order_hybrid(cost, group):
    """Groups ordered by total cost descending; LPT within each group."""
    df = pd.DataFrame({"c": cost, "g": group})
    tot = df.groupby("g")["c"].sum().sort_values(ascending=False)
    rank = {g: i for i, g in enumerate(tot.index)}
    df["gr"] = df["g"].map(rank)
    df = df.sort_values(["gr", "c"], ascending=[True, False])
    return df["c"].to_numpy()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", default=str(ROOT.parent / "MAP" / "results" / "derived"
                                          / "runs.parquet"))
    ap.add_argument("--covariates", default=str(ROOT / "tables"
                                                / "landscape_covariates.csv"))
    ap.add_argument("--multipliers", default=str(ROOT / "tables"
                                                 / "hpo_multipliers_5hp_min10.json"))
    ap.add_argument("--cores", type=int, nargs="*", default=[128, 512, 1024, 2048, 4096])
    args = ap.parse_args()

    blocks = predicted_costs(Path(args.runs), Path(args.covariates),
                             Path(args.multipliers))
    cost, group = expand(blocks)
    total_h = cost.sum() / 3600
    print(f"{len(cost):,} tasks, {total_h:,.0f} CPU-hours predicted")
    print(f"per-task seconds: min {cost.min():.1f}  median {np.median(cost):.0f}  "
          f"max {cost.max():,.0f}  ratio {cost.max()/max(cost.min(),1e-9):,.0f}x\n")

    orders = {"current (group by matrix)": order_current,
              "LPT (longest first)": order_lpt,
              "hybrid (group LPT + within)": order_hybrid}
    print(f"{'cores':>6s}  {'ordering':30s} {'makespan':>10s} {'util':>7s} {'idle core-h':>12s}")
    for c in args.cores:
        for name, fn in orders.items():
            ms, util = makespan(fn(cost, group), c)
            idle = (ms * c - cost.sum()) / 3600
            print(f"{c:6d}  {name:30s} {ms/3600:9.1f}h {100*util:6.1f}% {idle:11,.0f}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
