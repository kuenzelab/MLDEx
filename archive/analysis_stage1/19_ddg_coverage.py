#!/usr/bin/env python3
# MLDEx - Coverage of the predicted DDG used as a stability prefilter, and what it implies
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Coverage of the predicted DDG used as a stability prefilter, and what it implies
for the seed pool.

Two facts about the DDG column that neither the filter statistics nor the reported
Spearman correlation expose:

  1. DDG is not present for every variant. Where it was not computed the column carries
     0.0, which is indistinguishable from a computed value of zero at the point where the
     filter is applied. The distinction is recoverable from the source CSV: computed
     values are written to four decimal places, placeholders to one ("0.0"). Since the
     filter is DDG <= 0.5, an uncomputed variant passes. On PHOT that is 98.7% of the
     library, so the filter is a near no-op there and the reported working-library size
     conceals it.

  2. The seed pool is the head of an UNSTABLE sort on the same column. src/mldex/simulation/mlde.py,
     which produced this corpus, builds it as

         order = elig[np.argsort(ddg[elig])]          # most stable first
         cut   = max(n_start, int(0.3 * len(order)) + 1)
         pool  = order[:cut]

     np.argsort defaults to quicksort (introsort), whose order among equal keys is an
     implementation detail rather than a defined property of the data. Since 59% to 99.8%
     of each eligible set is tied at 0.0, most of the pool is selected by that detail. The
     direct test is to vary only the sort kind and see whether the pool changes, which is
     what this script does; on YAP1 the pool's maximum fitness moves by a factor of four.

     Note the fraction is 0.3, not the 0.15 of the legacy Code/12_MAP_Benchmark_ZS_setup.py.
     That script did not produce this corpus and its constants do not describe it.

The empirical starting-set score is read from the run log (cycle 1 best_known_before)
rather than assumed.

No new simulation. Reads Data/Protein_Gym_Datasets/*.csv and results/derived/cycles.parquet.

Notes:
    - mldex compares the raw DDG against the threshold and does not round it. The
      legacy
    - further GFP variants with raw values 0.5001-0.5005 and give a working library of
      48,761.
    - The run log records 48,756 for every GFP run, matching the unrounded comparison;
      GFP is
    - the only library with any variant within 0.001 of the threshold, so it is the only
      one
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

warnings.filterwarnings("ignore")
T = S.TABLES

DELTA_EXCL = 0.5
SEED_FRAC = 0.3
R_TOP = 0.95
SCORE_ROUND = 3


def _read(ds: str) -> pd.DataFrame:
    p = S.ROOT / "Data" / "Protein_Gym_Datasets" / f"{ds}.csv"
    d = pd.read_csv(p, low_memory=False)
    ddg_col = [c for c in d.columns if "G" in c and ("Δ" in c or "dd" in c.lower())][0]
    out = pd.DataFrame({
        "mutant": d["mutant"].astype(str),
        "ddg": pd.to_numeric(d[ddg_col], errors="coerce"),
        "ddg_raw_str": d[ddg_col].astype(str),
        "fit": pd.to_numeric(d["Norm_Score_1"], errors="coerce").round(SCORE_ROUND),
    })
    out["n_mut"] = out["mutant"].str.count(":") + 1
    out["file_row"] = np.arange(len(out))
    return out


def _decimals(s: pd.Series) -> pd.Series:
    """Decimal places as written in the source file. Placeholders are '0.0'."""
    has = s.str.contains(r"\.", regex=True)
    return s.str.split(".").str[-1].str.len().where(has, 0)


def coverage() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Per-library and per-mutation-count coverage of the DDG column."""
    print("\n[1] DDG coverage")
    lib_rows, mut_rows, macros = [], [], {}
    for ds in S.DATASETS:
        d = _read(ds)
        scored = d["ddg"] != 0
        dec = _decimals(d["ddg_raw_str"])

        rho_all = sps.spearmanr(d["ddg"], d["fit"], nan_policy="omit").statistic
        rho_sc = sps.spearmanr(d.loc[scored, "ddg"], d.loc[scored, "fit"],
                               nan_policy="omit").statistic

        keep = d["ddg"] <= DELTA_EXCL
        tgt = d["fit"] >= R_TOP * d["fit"].max()
        removed = ~keep

        lib_rows.append({
            "dataset": ds,
            "n_variants": len(d),
            "n_scored": int(scored.sum()),
            "frac_scored": float(scored.mean()),
            "n_placeholder_zero": int((~scored).sum()),
            "frac_placeholder_zero": float((~scored).mean()),
            "ddg_min": float(d["ddg"].min()),
            "ddg_max": float(d["ddg"].max()),
            "ddg_min_abs_nonzero": float(d.loc[scored, "ddg"].abs().min()),
            "n_one_decimal": int((dec == 1).sum()),
            "n_four_decimal": int((dec == 4).sum()),
            "rho_all_rows": float(rho_all),
            "rho_scored_only": float(rho_sc),
            "n_removed_by_filter": int(removed.sum()),
            "n_removed_scored": int((removed & scored).sum()),
            "n_removed_single": int((removed & (d["n_mut"] == 1)).sum()),
            "n_removed_multi": int((removed & (d["n_mut"] > 1)).sum()),
            "n_targets": int(tgt.sum()),
            "n_targets_removed": int((tgt & removed).sum()),
            "n_targets_scored": int((tgt & scored).sum()),
        })

        for k, g in d.groupby("n_mut"):
            sc = g["ddg"] != 0
            mut_rows.append({
                "dataset": ds, "n_mut": int(k), "n": len(g),
                "n_scored": int(sc.sum()), "frac_scored": float(sc.mean()),
                "ddg_min": float(g["ddg"].min()), "ddg_max": float(g["ddg"].max()),
            })

        print(f"  {ds:5s} n={len(d):7,}  scored={int(scored.sum()):6,} "
              f"({100*scored.mean():6.2f}%)  range {d['ddg'].min():+.3f}..{d['ddg'].max():+.3f}"
              f"  rho all={rho_all:+.3f} scored={rho_sc:+.3f}"
              f"  targets removed {int((tgt & removed).sum())}/{int(tgt.sum())}")

    L = pd.DataFrame(lib_rows).set_index("dataset")
    M = pd.DataFrame(mut_rows)

    for ds in S.DATASETS:
        m = M[(M["dataset"] == ds) & (M["n_mut"] > 1)]
        macros[f"ddg_frac_scored_{ds}"] = round(100 * L.loc[ds, "frac_scored"], 2)
        macros[f"ddg_n_scored_{ds}"] = int(L.loc[ds, "n_scored"])
        macros[f"ddg_rho_scored_{ds}"] = round(float(L.loc[ds, "rho_scored_only"]), 3)
        macros[f"ddg_multi_frac_scored_{ds}"] = round(
            100 * m["n_scored"].sum() / max(m["n"].sum(), 1), 4)
    macros["ddg_phot_multi_unscored"] = int(
        M[(M["dataset"] == "PHOT") & (M["n_mut"] > 1)]["n"].sum()
        - M[(M["dataset"] == "PHOT") & (M["n_mut"] > 1)]["n_scored"].sum())
    macros["ddg_frac_scored_min"] = round(100 * float(L["frac_scored"].min()), 2)
    macros["ddg_frac_scored_max"] = round(100 * float(L["frac_scored"].max()), 2)
    return L.reset_index(), M, macros


def seed_pool() -> tuple[pd.DataFrame, dict]:
    """Composition of the most-stable-30% pool, and its dependence on the sort kind.

    Reproduces src/mldex/simulation/mlde.py::_select_start. The pool does not depend on n_start for
    any library in this corpus, because 30% of the eligible set exceeds every n_start
    level run; the n_start column is retained only to record the sampled fraction.

    The sort-kind columns are the test. All three kinds implement the same documented
    rule --- most stable first --- and differ only in how they order equal keys. Any
    difference between them is therefore a property of the implementation and not of the
    data, and is inherited by every campaign seeded this way.
    
    Notes:
        - the manuscript population is the balanced block, so the pool is reported at
          the
        - levels the block contains; n_start = 3000 is the only level that would enlarge
          it
        - same rule, different tie-break: any spread here is implementation, not data
    """
    print("\n[2] seed pool composition (mldex rule: most stable 30%, np.argsort)")
    rows, macros = [], {}
    _r = pd.read_parquet(S.ROOT / "results" / "derived" / "runs.parquet",
                         columns=["dataset", "n_start"])
    ran = {(d, int(n)) for d, n in _r.drop_duplicates().itertuples(index=False)}
    n_start_levels = sorted(int(x) for x in _r["n_start"].unique()
                            if x <= S.PRIMARY_NSTART_MAX)

    for ds in S.DATASETS:
        d = _read(ds).reset_index(drop=True)
        keep = d["ddg"].to_numpy() <= DELTA_EXCL
        lib = d[keep].reset_index(drop=True)
        y = lib["fit"].to_numpy(float)
        g = lib["ddg"].to_numpy(float)
        target = R_TOP * float(y.max())
        elig = np.where(y < target)[0]

        pools = {}
        for kind in ("stable", "quicksort", "heapsort"):
            order = elig[np.argsort(g[elig], kind=kind)]
            cut = max(min(n_start_levels), int(SEED_FRAC * len(order)) + 1)
            pools[kind] = order[:cut]
        p = pools["quicksort"]
        tied = g[p] == 0

        for ns in n_start_levels:
            cut = max(ns, int(SEED_FRAC * len(elig)) + 1)
            rows.append({
                "dataset": ds, "n_start": ns, "executed": (ds, ns) in ran,
                "n_library": int(len(lib)), "n_eligible": int(len(elig)),
                "pool_size": int(cut),
                "pool_frac_of_library": cut / len(lib),
                "n_start_frac_of_pool": ns / cut,
                "pool_n_scored": int((~tied).sum()),
                "pool_n_tied_zero": int(tied.sum()),
                "pool_frac_tied_zero": float(tied.mean()),
                "pool_fit_mean": float(y[p].mean()),
                "pool_fit_max": float(y[p].max()),
                "pool_nmut_mean": float(lib["n_mut"].to_numpy()[p].mean()),
                "library_nmut_mean": float(lib["n_mut"].mean()),
                "pool_fit_max_stable": float(y[pools["stable"]].max()),
                "pool_fit_max_quicksort": float(y[pools["quicksort"]].max()),
                "pool_fit_max_heapsort": float(y[pools["heapsort"]].max()),
                "pool_fit_mean_stable": float(y[pools["stable"]].mean()),
                "pool_fit_mean_quicksort": float(y[pools["quicksort"]].mean()),
                "pool_fit_mean_heapsort": float(y[pools["heapsort"]].mean()),
                "sortkind_max_spread": float(
                    max(y[pools[k]].max() for k in pools)
                    - min(y[pools[k]].max() for k in pools)),
            })
        r = next(x for x in rows if x["n_start"] == 1000 and x["dataset"] == ds)
        print(f"  {ds:5s} eligible={len(elig):7,} pool={r['pool_size']:6,} "
              f"({100*r['pool_frac_of_library']:.1f}% of library)  "
              f"tied@0={100*r['pool_frac_tied_zero']:6.2f}%  "
              f"pool max fitness by sort kind: "
              f"stable={r['pool_fit_max_stable']:.3f} "
              f"quick={r['pool_fit_max_quicksort']:.3f} "
              f"heap={r['pool_fit_max_heapsort']:.3f}")

    P = pd.DataFrame(rows)
    base = P[P["n_start"] == 1000].set_index("dataset")
    for ds in S.DATASETS:
        macros[f"seed_frac_tied_{ds}"] = round(100 * float(base.loc[ds, "pool_frac_tied_zero"]), 2)
        macros[f"seed_pool_size_{ds}"] = int(base.loc[ds, "pool_size"])
        macros[f"seed_nstart_frac_pool_{ds}"] = round(
            100 * float(base.loc[ds, "n_start_frac_of_pool"]), 1)
        macros[f"seed_sortspread_{ds}"] = round(float(base.loc[ds, "sortkind_max_spread"]), 3)
        macros[f"seed_poolmax_stable_{ds}"] = round(float(base.loc[ds, "pool_fit_max_stable"]), 3)
        macros[f"seed_poolmax_heap_{ds}"] = round(float(base.loc[ds, "pool_fit_max_heapsort"]), 3)
    macros["seed_frac_tied_max"] = round(100 * float(base["pool_frac_tied_zero"].max()), 2)
    macros["seed_frac_tied_min"] = round(100 * float(base["pool_frac_tied_zero"].min()), 2)
    macros["seed_sortspread_max"] = round(float(base["sortkind_max_spread"].max()), 3)
    macros["seed_pool_frac"] = round(100 * SEED_FRAC, 0)
    return P, macros


def reproduce_starting_sets() -> tuple[pd.DataFrame, dict]:
    """Does the released code reproduce the starting sets the campaigns used?

    _select_start is the first consumer of default_rng(seed), so the draw is a pure
    function of (dataset, n_start, seed) plus the tie order of np.argsort. Re-running it
    here and comparing against cycle 1's best_known_before therefore tests exactly one
    thing: whether that tie order is portable.
    """
    print("\n[2b] reproducing the campaign starting sets")
    sys.path.insert(0, str(S.ROOT))
    from mldex.simulation.mlde import _select_start

    class _Cfg:
        def __init__(self, n_start):
            self.n_start, self.start = n_start, "ddg"

    c = pd.read_parquet(S.ROOT / "results" / "derived" / "cycles.parquet",
                        columns=["run_id", "cycle", "best_known_before"])
    r = pd.read_parquet(S.ROOT / "results" / "derived" / "runs.parquet",
                        columns=["run_id", "dataset", "n_start", "seed"])
    obs = (c[c["cycle"] == 1].merge(r, on="run_id")
           .groupby(["dataset", "n_start", "seed"], observed=True)["best_known_before"]
           .max().reset_index())

    rows = []
    for ds in S.DATASETS:
        d = _read(ds).reset_index(drop=True)
        keep = d["ddg"].to_numpy() <= DELTA_EXCL
        y = d["fit"].to_numpy(float)[keep]
        g = d["ddg"].to_numpy(float)[keep]
        target = R_TOP * float(y.max())
        for t in obs[obs["dataset"] == ds].itertuples():
            rng = np.random.default_rng(int(t.seed))
            idx = _select_start(y, g, _Cfg(int(t.n_start)), rng, target)
            rows.append({"dataset": ds, "n_start": int(t.n_start), "seed": int(t.seed),
                         "observed_start_best": float(t.best_known_before),
                         "reproduced_start_best": float(y[idx].max()),
                         "matches": abs(float(t.best_known_before)
                                        - float(y[idx].max())) < 5e-4})
    R_ = pd.DataFrame(rows)
    n_ok, n = int(R_["matches"].sum()), len(R_)
    print(f"  {n_ok}/{n} (library, n_start, seed) cells reproduce on this NumPy build "
          f"({np.__version__})")
    return R_, {"seed_repro_n_match": n_ok, "seed_repro_n_cells": n,
                "seed_repro_numpy": np.__version__}


def starting_scores() -> tuple[pd.DataFrame, dict]:
    """Empirical best score in the starting set, from cycle 1 of the run log."""
    print("\n[3] empirical starting-set score")
    c = pd.read_parquet(S.ROOT / "results" / "derived" / "cycles.parquet",
                        columns=["dataset", "n_start", "run_id", "cycle",
                                 "best_known_before", "library_max", "target"])
    c1 = c[c["cycle"] == 1].drop_duplicates("run_id")
    c1 = c1.assign(frac=c1["best_known_before"] / c1["library_max"])
    g = (c1.groupby(["dataset", "n_start"])
         .agg(n_runs=("run_id", "size"),
              start_best_mean=("best_known_before", "mean"),
              start_best_min=("best_known_before", "min"),
              start_best_max=("best_known_before", "max"),
              frac_of_library_max=("frac", "mean"),
              target=("target", "mean"))
         .reset_index())
    g["gap_to_target_pp"] = 100 * (g["target"] - g["start_best_mean"])
    per_lib = c1.groupby("dataset")["frac"].mean()
    for ds in S.DATASETS:
        print(f"  {ds:5s} best-in-start / library max = {per_lib[ds]:.3f}")
    macros = {f"start_frac_libmax_{ds}": round(100 * float(per_lib[ds]), 1)
              for ds in S.DATASETS}
    macros["start_frac_libmax_pooled"] = round(100 * float(c1["frac"].mean()), 1)
    macros["start_gap_to_target_min_pp"] = round(float(g["gap_to_target_pp"].min()), 2)
    macros["start_gap_to_target_max_pp"] = round(float(g["gap_to_target_pp"].max()), 2)
    return g, macros


def main() -> None:
    L, M, m1 = coverage()
    P, m2 = seed_pool()
    Rp, m2b = reproduce_starting_sets()
    G, m3 = starting_scores()

    L.to_csv(T / "ddg_coverage_by_library.csv", index=False)
    M.to_csv(T / "ddg_coverage_by_mutation_count.csv", index=False)
    P.to_csv(T / "seed_pool_composition.csv", index=False)
    Rp.to_csv(T / "seed_pool_reproduction.csv", index=False)
    G.to_csv(T / "starting_set_scores.csv", index=False)

    out = {**m1, **m2, **m2b, **m3}
    (T / "ddg_coverage_summary.json").write_text(json.dumps(out, indent=2, sort_keys=True))
    print(f"\nwrote 4 tables + ddg_coverage_summary.json ({len(out)} values)")


if __name__ == "__main__":
    main()
