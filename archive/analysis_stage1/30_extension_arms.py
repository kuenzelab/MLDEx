#!/usr/bin/env python3
# MLDEx - ESM-C and SLAE: parity check, and where the four arms rank among the 28
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""ESM-C and SLAE: parity check, and where the four arms rank among the 28.

Both were executed after the main campaign and written to their own result files rather
than to the master log. style.EXTRA_CSVS merges them at load, so they are levels of the
balanced block like any other representation and every span, variance component, bound and
rank vector in this study is computed over all 28. What remains for this script is the
check that justifies that merge --- that the design matches the block cell for cell --- and
the placement of the four arms in the representation ranking.

Parity is verified rather than assumed: same stability threshold, same seeding rule, same
HPO cadence, n_start <= 1000, and one run per designed (library x regressor x batch x
initial set x policy x seed) cell.

Both files are shard concatenations with ~91% duplicate rows, so run_id deduplication is
mandatory; without it every count is inflated about twelvefold.

SLAE is the Strictly Local All-atom Environment autoencoder (bioRxiv 2025.10.03.680398),
which encodes each residue's local atomic environment into a 128-dimensional vector from
full-atom coordinates. Mutant side chains are built with FASPR on the wild-type backbone,
so unlike a sequence embedding it cannot be produced by an identity swap. It enters in the
same three pooling variants as the other per-residue representations.

No new simulation. Reads results/mldex_{esmc,slae}.csv.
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
RNG = np.random.default_rng(20260805)
NBOOT = 2000
CLUSTER = ["dataset", "n_start", "n_gain", "seed"]


def _load_extension() -> pd.DataFrame:
    out = []
    for f in ("mldex_esmc", "mldex_slae"):
        p = S.ROOT / "mldex" / "results" / f"{f}.csv"
        d = pd.read_csv(p)
        n0 = len(d)
        d = d.drop_duplicates("run_id")
        print(f"  {f}: {n0:,} rows -> {len(d):,} unique runs "
              f"({100 * (1 - len(d) / n0):.0f}% shard duplication removed)")
        out.append(d)
    d = pd.concat(out, ignore_index=True)
    return d[d["n_start"] <= S.PRIMARY_NSTART_MAX]


def check_parity(ext: pd.DataFrame, blk: pd.DataFrame) -> dict:
    """The merged arms must match the block's design cell for cell, or the merge is unsound."""
    print("\n[1] parity with the balanced block")
    facs = ["dataset", "model", "n_gain", "n_start", "acquisition", "seed"]
    want = {tuple(x) for x in blk[facs].drop_duplicates().itertuples(index=False)}
    ok = {}
    for emb, g in ext.groupby("embedding"):
        have = {tuple(x) for x in g[facs].drop_duplicates().itertuples(index=False)}
        ok[emb] = {"n_runs": len(g), "designed_cells": len(want),
                   "cells_present": len(have & want),
                   "complete": have >= want,
                   "delta_excl": sorted(g["delta_excl"].unique()),
                   "start": sorted(g["start"].unique()),
                   "hpo_every": sorted(g["hpo_every"].unique())}
        print(f"  {emb:14s} {len(g):5,} runs, {len(have & want):5,}/{len(want):,} designed "
              f"cells, complete={have >= want}")
    return ok


def rank_with_block(ext: pd.DataFrame, blk: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Where the four later arms land among all 28 representations.
    
    Notes:
        - The four arms are levels of the block now, so they are already in `blk`;
          ranking
        - must come from the block alone or their runs are counted twice.
    """
    print("\n[2] marginal success, all 28 representations")
    new = set(ext["embedding"].unique())
    both = blk[["embedding", "dataset", "n_start", "n_gain", "acquisition", "seed",
                "success"]].copy()
    both["arm"] = np.where(both["embedding"].isin(new), "added later", "main campaign")

    def boot(g: pd.DataFrame) -> tuple[float, float, float]:
        k = g.groupby(CLUSTER, observed=True)["success"].mean().to_numpy()
        dr = np.array([k[RNG.integers(0, len(k), len(k))].mean() for _ in range(NBOOT)])
        return 100 * k.mean(), 100 * np.percentile(dr, 2.5), 100 * np.percentile(dr, 97.5)

    rows = []
    for emb, g in both.groupby("embedding", observed=True):
        m, lo, hi = boot(g)
        per = {ds: 100 * g[g["dataset"] == ds]["success"].mean() for ds in S.DATASETS}
        rows.append({"embedding": emb, "arm": g["arm"].iloc[0], "n_runs": len(g),
                     "success_pct": m, "ci_lo": lo, "ci_hi": hi, **{f"success_{k}": v
                                                                    for k, v in per.items()}})
    R = pd.DataFrame(rows).sort_values("success_pct", ascending=False).reset_index(drop=True)
    R["rank"] = np.arange(1, len(R) + 1)
    ext_names = sorted(ext["embedding"].unique())
    print(f"  {len(R)} representations ranked; the later arms fall at:")
    for e in ext_names:
        r = R[R["embedding"] == e].iloc[0]
        print(f"    {e:14s} rank {int(r['rank']):2d}/{len(R)}  "
              f"{r['success_pct']:5.2f}% ({r['ci_lo']:.2f}-{r['ci_hi']:.2f})")
    best = R.iloc[0]
    print(f"  best overall: {best['embedding']} at {best['success_pct']:.2f}%")

    macros = {"ext_n_repr_total": int(len(R)),
              "ext_n_repr_block": int(blk["embedding"].nunique()),
              "ext_n_repr_new": len(ext_names),
              "ext_n_runs": int(len(ext)),
              "ext_best_name": str(best["embedding"]),
              "ext_best_pct": round(float(best["success_pct"]), 2)}
    for e in ext_names:
        r = R[R["embedding"] == e].iloc[0]
        tag = e.replace(":", "_").replace("-", "_")
        macros[f"ext_rank_{tag}"] = int(r["rank"])
        macros[f"ext_pct_{tag}"] = round(float(r["success_pct"]), 2)
        macros[f"ext_lo_{tag}"] = round(float(r["ci_lo"]), 2)
        macros[f"ext_hi_{tag}"] = round(float(r["ci_hi"]), 2)
    return R, macros


def per_library(ext: pd.DataFrame, blk: pd.DataFrame) -> pd.DataFrame:
    """Whether the later arms rank differently inside a library than pooled."""
    print("\n[3] per-library placement")
    both = blk[["embedding", "dataset", "success"]]
    rows = []
    for ds in S.DATASET_ORDER:
        g = (both[both["dataset"] == ds].groupby("embedding", observed=True)["success"]
             .mean().sort_values(ascending=False))
        for e in sorted(ext["embedding"].unique()):
            rows.append({"dataset": ds, "embedding": e,
                         "rank": int(list(g.index).index(e) + 1), "n_repr": len(g),
                         "success_pct": 100 * float(g[e])})
        print(f"  {ds:5s} " + "  ".join(
            f"{e}:{list(g.index).index(e) + 1}" for e in sorted(ext["embedding"].unique())))
    return pd.DataFrame(rows)


def main() -> None:
    print("ESM-C and SLAE: parity and placement")
    ext = _load_extension()
    blk = S.load_runs()
    blk = blk[blk["n_start"] <= S.PRIMARY_NSTART_MAX]

    par = check_parity(ext, blk)
    R, macros = rank_with_block(ext, blk)
    P = per_library(ext, blk)

    R.to_csv(T / "extension_representation_ranking.csv", index=False)
    P.to_csv(T / "extension_per_library_rank.csv", index=False)
    pd.DataFrame(par).T.to_csv(T / "extension_parity.csv")
    macros["ext_parity_complete"] = bool(all(v["complete"] for v in par.values()))
    (T / "extension_summary.json").write_text(json.dumps(macros, indent=2, sort_keys=True))
    print(f"\nwrote 3 tables + extension_summary.json ({len(macros)} values)")


if __name__ == "__main__":
    main()
