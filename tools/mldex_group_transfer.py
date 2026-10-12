# MLDEx - Does the transfer gap survive holding out related landscapes together?
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Does the transfer gap survive holding out related landscapes together?

Leave-one-landscape-out can be optimistic when two landscapes come from the same protein: the
configuration is selected on a relative of the landscape it is then scored on. Two of the 16
pairs share a UniProt accession -- GB1 and GB1 pairs (SPG1_STRSG), ParD3 and ParD3b
(F7YBW8_MESOW) -- and two more share a source study without sharing a protein, STAB1
(UBE4B_HUMAN) and STAB2 (HECD1_HUMAN), both from Tsuboyama 2023.

Three held-out schemes are compared, each run with the same leaderboard rule:
  landscape  leave one landscape out                       (16 folds, as in the manuscript)
  protein    same-accession landscapes held out together   (14 folds)
  study      also the two same-study stability domains     (13 folds)

The transfer gap is the pooled (corpus-wide) success of the selected configuration minus its
success on the held-out fold. A gap that grows under the stricter schemes would mean the
manuscript's estimate is optimistic.

Usage:
    python tools/mldex_group_transfer.py --runs results/derived/mldex_runs.parquet

Author: Raj
License: MIT
"""
import argparse
import os

import numpy as np
import pandas as pd

GROUPS = {
    "landscape": {},
    "protein": {"GB1": "SPG1", "GB1pairs": "SPG1", "PARD3": "PARD3", "PARD3b": "PARD3"},
    "study": {"GB1": "SPG1", "GB1pairs": "SPG1", "PARD3": "PARD3", "PARD3b": "PARD3",
              "STAB1": "TSUBOYAMA", "STAB2": "TSUBOYAMA"},
}
RNG = np.random.default_rng(606)
NBOOT = 2000


def gaps(per, grouping, quantile=0.10):
    """Per-fold (pooled - held out) for the leaderboard rule and the top-decile rule."""
    pooled = per.mean(axis=1)
    rk = per.rank(ascending=False)
    n = len(per)
    key = {lib: grouping.get(lib, lib) for lib in per.columns}
    folds = sorted(set(key.values()))
    out = []
    for f in folds:
        held = [lib for lib in per.columns if key[lib] == f]
        train = per.drop(columns=held)
        rtr = rk.drop(columns=held)
        lead = train.mean(axis=1).idxmax()
        freq = (rtr <= n * quantile).sum(axis=1).idxmax()
        out.append(dict(fold=f, n_held=len(held),
                        leader_pick=lead, leader_held=float(per.loc[lead, held].mean()),
                        leader_pooled=float(pooled[lead]),
                        freq_pick=freq, freq_held=float(per.loc[freq, held].mean()),
                        freq_pooled=float(pooled[freq])))
    g = pd.DataFrame(out)
    g["leader_gap"] = g["leader_pooled"] - g["leader_held"]
    g["freq_gap"] = g["freq_pooled"] - g["freq_held"]
    return g


def boot_ci(v):
    v = np.asarray(v, float)
    bs = [np.mean(RNG.choice(v, len(v), replace=True)) for _ in range(NBOOT)]
    return v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/derived/mldex_runs.parquet")
    ap.add_argument("--out", default="results/derived/final")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    r = pd.read_parquet(a.runs, columns=["dataset", "embedding", "model", "acquisition",
                                         "prim_at_start", "prim_at_100", "prim_at_400"])
    el = r[(r["model"] != "gaussian_process") & (~r["prim_at_start"])
           & (r["acquisition"] == "greedy") & (r["embedding"] != "esmc_600m")].copy()
    el["combo"] = el["embedding"] + "+" + el["model"]

    rows, detail = [], []
    for ep, label in (("prim_at_400", "400 assays"), ("prim_at_100", "100 assays")):
        per = el.groupby(["combo", "dataset"])[ep].mean().unstack()
        for scheme, mapping in GROUPS.items():
            g = gaps(per, mapping)
            g.insert(0, "scheme", scheme)
            g.insert(0, "budget", label)
            detail.append(g)
            m, lo, hi = boot_ci(g["leader_gap"])
            mf, lof, hif = boot_ci(g["freq_gap"])
            rows.append(dict(budget=label, scheme=scheme, folds=len(g),
                             leader_gap_pp=100 * m, leader_lo=100 * lo, leader_hi=100 * hi,
                             freq_gap_pp=100 * mf, freq_lo=100 * lof, freq_hi=100 * hif,
                             leader_distinct_picks=g["leader_pick"].nunique()))
    S = pd.DataFrame(rows)
    D = pd.concat(detail, ignore_index=True)
    S.to_csv(f"{a.out}/G1_group_transfer_summary.csv", index=False)
    D.to_csv(f"{a.out}/G1_group_transfer_folds.csv", index=False)
    print(S.round(2).to_string(index=False))
    print("\nscheme folds: landscape=16, protein=14 (GB1 pair, ParD3 pair merged), "
          "study=13 (also STAB1+STAB2)")


if __name__ == "__main__":
    main()
