# MLDEx - Every representation against every landscape, for every regressor and budget
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Every representation against every landscape, for every regressor and budget.

The headline tables report only the leading combinations. This is the complete cell-by-cell
picture the design supports: all 28 representations crossed with all 8 analysed regressors,
scored on each of the 16 landscapes, at each of the three assay budgets -- 10,752 cells.

ESM-C is included here, unlike in the comparisons that rank combinations against one another,
where it is excluded as pre-registered because its read-out layer was tuned per landscape.
This table describes rather than ranks, so including it costs nothing and omitting it would
leave a hole in a matrix that claims to be complete.

Greedy acquisition only, and campaigns whose initial set already held a target are excluded,
so the population matches every other table in results/derived/final.

This used to live inside the figure script that draws the matrices, which made a derived
table reachable only by running matplotlib. It is a table; it belongs in the analysis.

Usage:
    python tools/mldex_full_matrix_table.py --runs results/derived/mldex_runs.parquet \
        --out results/derived/final
"""
import argparse
import os
import sys

import pandas as pd

MODELS = ["linear", "ridge", "elastic_net", "svr", "rf", "lightgbm", "xgboost", "mlp"]
BUDGETS = [("prim_at_100", 100), ("prim_at_200", 200), ("prim_at_400", 400)]


def build(runs):
    """Mean success per representation, regressor and landscape, at each budget."""
    d = runs[(runs["acquisition"] == "greedy") & (~runs["prim_at_start"])
             & (runs["model"].isin(MODELS))]
    rows = []
    for ep, A in BUDGETS:
        t = d.groupby(["embedding", "model", "dataset"])[ep].mean().reset_index()
        t = t.rename(columns={ep: "success"})
        t["assays"] = A
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/derived/mldex_runs.parquet")
    ap.add_argument("--out", default="results/derived/final")
    a = ap.parse_args()

    runs = pd.read_parquet(a.runs, columns=["embedding", "model", "dataset", "acquisition",
                                            "prim_at_start", "prim_at_100", "prim_at_200",
                                            "prim_at_400"])
    long = build(runs)
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, "E6_all_combos_by_library.csv")
    long.to_csv(out, index=False)
    print(f"wrote {out}: {len(long)} cells, "
          f"{long['embedding'].nunique()} representations x {long['model'].nunique()} "
          f"regressors x {long['dataset'].nunique()} landscapes x "
          f"{long['assays'].nunique()} budgets")
    return 0


if __name__ == "__main__":
    sys.exit(main())
