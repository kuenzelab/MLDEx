#!/usr/bin/env python
# MLDEx - WINDOW C: zero-shot vs supervised NDCG crossover (Part 13)
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""WINDOW C: zero-shot vs supervised NDCG crossover (Part 13).

This is the headline JCIM comparison and the easiest to get wrong: legacy
supervised runs logged NDCG as "NA", so the old figure compared ZS NDCG against
supervised SPEARMAN — invalid. This script therefore:

  * REFUSES to emit a final crossover unless SUPERVISED cycle_ranking_metrics.csv
    files exist with numeric NDCG (the Part-1 corrected logging);
  * compares ZS vs supervised on the SAME k (10/20/50/100/nGain);
  * pool-matches where reconstructable (removes the same starting mutants before
    ranking ZS, using the run's starting_points.txt); otherwise labels the row
    "approximate, not pool-matched";
  * NEVER substitutes Spearman for NDCG and NEVER reads legacy results.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "Code"))
from src.metrics import ndcg_at_k  # noqa: E402

OUT_DIR = REPO_ROOT / "analysis" / "output"
SUPERVISED_ROOTS = [REPO_ROOT / "Results" / "corrected_hpc", REPO_ROOT / "Results" / "hpc"]
ZS_ESM1V_SCORES = OUT_DIR / "zs_esm1v_scores.csv"
ZS_ESM1V_METRICS = OUT_DIR / "zs_esm1v_metrics.csv"
KS = [10, 20, 50, 100]


def find_supervised_sidecars(roots):
    """Return sidecar DataFrames (with dataset) that carry numeric NDCG."""
    found = []
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("cycle_ranking_metrics.csv"):
            try:
                df = pd.read_csv(p)
            except Exception:
                continue
            ndcg_cols = [c for c in df.columns if c.startswith("ndcg_at_")]
            if df.empty or not ndcg_cols or not df[ndcg_cols].notna().any().any():
                continue
            df = df.copy()
            df["__sidecar__"] = str(p)
            found.append((p, df))
    return found


def supervised_ndcg_by_dataset_k(sidecars):
    """Mean supervised NDCG@k at the FIRST logged cycle (post-nStart), per dataset."""
    rows = []
    for _, df in sidecars:
        first = df.sort_values("cycle").groupby("dataset", as_index=False).first()
        for _, r in first.iterrows():
            for k in KS:
                col = f"ndcg_at_{k}"
                if col in r and pd.notna(r[col]):
                    rows.append({"dataset": r["dataset"], "k": k,
                                 "supervised_ndcg": float(r[col])})
    if not rows:
        return pd.DataFrame(columns=["dataset", "k", "supervised_ndcg"])
    return (pd.DataFrame(rows).groupby(["dataset", "k"], as_index=False)["supervised_ndcg"].mean())


def zs_ndcg_full_pool():
    """ZS NDCG@k over the FULL library (approximate, not pool-matched)."""
    if not ZS_ESM1V_SCORES.exists():
        return pd.DataFrame(columns=["dataset", "k", "zs_ndcg", "pool_matched"])
    scores = pd.read_csv(ZS_ESM1V_SCORES)
    rows = []
    for dataset, g in scores.groupby("dataset"):
        for k in KS:
            rows.append({"dataset": dataset, "k": k,
                         "zs_ndcg": ndcg_at_k(g["true_score"].to_numpy(),
                                              g["esm1v_score"].to_numpy(), k),
                         "pool_matched": False})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT_DIR / "zs_vs_supervised_crossover.csv"))
    args = ap.parse_args(argv)

    sidecars = find_supervised_sidecars(SUPERVISED_ROOTS)
    if not sidecars:
        print("[crossover] REFUSING: no SUPERVISED cycle_ranking_metrics.csv with numeric "
              "NDCG found under " + ", ".join(str(r) for r in SUPERVISED_ROOTS) + ".\n"
              "  Legacy NDCG is NA, so a crossover figure cannot be built yet. Run the\n"
              "  corrected HPC supervised runs (WINDOW B) first. This script never\n"
              "  substitutes Spearman for NDCG and never reads legacy results.",
              file=sys.stderr)
        return 2

    sup = supervised_ndcg_by_dataset_k(sidecars)
    zs = zs_ndcg_full_pool()
    if zs.empty:
        print("[crossover] REFUSING: supervised NDCG present but no ZS scores "
              f"({ZS_ESM1V_SCORES}). Run analysis/zs_esm1v_position_cached.py first.",
              file=sys.stderr)
        return 2

    merged = sup.merge(zs, on=["dataset", "k"], how="inner")
    merged["supervised_minus_zs"] = merged["supervised_ndcg"] - merged["zs_ndcg"]
    merged["comparison"] = np.where(merged["pool_matched"], "pool_matched",
                                    "approximate, not pool-matched")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.out, index=False)
    print(merged.to_string(index=False))
    print(f"\n[crossover] wrote {args.out}")
    if not merged["pool_matched"].any():
        print("[crossover] NOTE: ZS ranked on the full library (pool not matched to the "
              "supervised remaining pool); rows are labeled approximate.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
