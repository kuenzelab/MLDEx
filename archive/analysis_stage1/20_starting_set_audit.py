#!/usr/bin/env python3
# MLDEx - A.2.5 --- what the starting set already contains, before any model is fitted
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""A.2.5 --- what the starting set already contains, before any model is fitted.

Success is defined as revealing a variant at or above 0.95 of the library maximum. The
starting set is drawn before the surrogate exists, so whatever it already contains is not
attributable to any configuration decision under test. This script measures that.

Three questions, all answerable from the existing run log:

  1. How far is the starting set from the target, per library and per n_start? Cycle 1's
     best_known_before is the best measured score among the starting variants.

  2. How much of the outcome is decided there? If a campaign begins a fraction of a
     percentage point below threshold, then reaching it is a short climb and the factors
     under test are compressed against a ceiling. Reported as success rate stratified by
     the starting gap, and as the cycle at which success occurs.

  3. Does n_start act through learning or through the order statistic? Starting sets are
     uniform samples from a fixed pool, so a larger sample has a better maximum for
     purely combinatorial reasons. The expected best of an n-sample from the pool's score
     distribution is computable directly from the pool, with no model involved; comparing
     it to the observed best separates the two.

This bears on the batch-size contrast (a contrast run at n_start + 400 assays starts from
whatever the starting set already holds) and on the library-level covariates (the seed
stratum is a different fraction of each library).

No new simulation. Reads results/derived/{runs,cycles}.parquet and the DMS tables.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import special as spc
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

warnings.filterwarnings("ignore")
T = S.TABLES
DERIVED = S.ROOT / "results" / "derived"
CLUSTER = ["dataset", "n_start", "n_gain", "seed"]

DELTA_EXCL = 0.5
SEED_FRAC = 0.3
R_TOP = 0.95


def _cycle1() -> pd.DataFrame:
    c = pd.read_parquet(DERIVED / "cycles.parquet",
                        columns=["run_id", "cycle", "best_known_before", "best_known_after",
                                 "batch_best"])
    c1 = c[c["cycle"] == 1].drop_duplicates("run_id")
    r = pd.read_parquet(DERIVED / "runs.parquet")
    r = r[r["n_start"] <= S.PRIMARY_NSTART_MAX]
    d = r.merge(c1[["run_id", "best_known_before"]], on="run_id", how="inner")
    d["start_best"] = d["best_known_before"]
    d["gap_pp"] = 100 * (d["target"] - d["start_best"])
    d["start_frac_of_max"] = d["start_best"] / d["library_max"]
    return d


def where_campaigns_begin(d: pd.DataFrame) -> pd.DataFrame:
    """Q1: the starting-set distribution, per library and n_start.
    
    Notes:
        - a starting set that already clears the threshold makes the campaign vacuous
    """
    print("\n[1] where campaigns begin")
    g = (d.groupby(["dataset", "n_start"], observed=True)
         .agg(n_runs=("run_id", "size"),
              start_best_mean=("start_best", "mean"),
              start_best_sd=("start_best", "std"),
              start_best_min=("start_best", "min"),
              start_best_max=("start_best", "max"),
              gap_pp_mean=("gap_pp", "mean"),
              gap_pp_min=("gap_pp", "min"),
              frac_of_libmax=("start_frac_of_max", "mean"),
              success=("success", "mean"))
         .reset_index())
    g["frac_start_at_or_above_target"] = (
        d.assign(hit=d["start_best"] >= d["target"])
        .groupby(["dataset", "n_start"], observed=True)["hit"].mean().to_numpy())
    for ds in S.DATASET_ORDER:
        s = g[g["dataset"] == ds]
        print(f"  {ds:5s} " + "  ".join(
            f"n{int(r.n_start)}:gap={r.gap_pp_mean:5.2f}pp" for r in s.itertuples()))
    return g


def decided_at_cycle_zero(d: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Q2: how much of the outcome the starting set already fixes.
    
    Notes:
        - success stratified by the starting gap, within library so the strata are
          comparable
        - cycle at which success is reached, among successful runs
        - how well the starting gap alone predicts the outcome, at the cluster level, so
          the
        - comparison is on the same unit the rest of the analysis uses
        - Within a library the gap still varies mainly with n_start, which is itself a
          factor
        - under test, so the correlation above is confounded by it. Holding n_start
          fixed
        - leaves only the seed-to-seed variation in the draw, which is the part of the
    """
    print("\n[2] how much is decided before the first fit")
    macros = {}

    rows = []
    edges = [0, 1, 2, 5, 10, 25, 50, 100]
    for ds in S.DATASET_ORDER:
        s = d[d["dataset"] == ds]
        b = pd.cut(s["gap_pp"], edges, include_lowest=True)
        for iv, gg in s.groupby(b, observed=True):
            if len(gg) < 30:
                continue
            rows.append({"dataset": ds, "gap_bin_lo": iv.left, "gap_bin_hi": iv.right,
                         "n_runs": len(gg), "success": float(gg["success"].mean())})
    B = pd.DataFrame(rows)

    cyc = pd.read_parquet(DERIVED / "cycles.parquet",
                          columns=["run_id", "cycle", "best_known_after"])
    ok = d[d["success"] == 1][["run_id", "target", "dataset", "n_gain", "n_start"]]
    m = cyc.merge(ok, on="run_id", how="inner")
    hit = m[m["best_known_after"] >= m["target"]].groupby("run_id")["cycle"].min()
    ok = ok.set_index("run_id").join(hit.rename("cycle_of_success")).reset_index()
    cs = (ok.groupby("dataset", observed=True)["cycle_of_success"]
          .agg(["size", "median", lambda x: float((x <= 1).mean()),
                lambda x: float((x <= 2).mean())]))
    cs.columns = ["n_successes", "median_cycle", "frac_in_cycle_1", "frac_by_cycle_2"]
    cs = cs.reset_index()
    for r in cs.itertuples():
        print(f"  {r.dataset:5s} successes={int(r.n_successes):6,}  "
              f"median cycle={r.median_cycle:4.1f}  "
              f"in cycle 1: {100*r.frac_in_cycle_1:5.1f}%  "
              f"by cycle 2: {100*r.frac_by_cycle_2:5.1f}%")

    cl = (d.groupby(CLUSTER, observed=True)
          .agg(gap=("gap_pp", "mean"), success=("success", "mean")).reset_index())
    rho_all = sps.spearmanr(cl["gap"], cl["success"]).statistic
    rho_within = {}
    for ds in S.DATASET_ORDER:
        s = cl[cl["dataset"] == ds]
        rho_within[ds] = float(sps.spearmanr(s["gap"], s["success"]).statistic)
    print(f"  rho(starting gap, scenario success): pooled {rho_all:+.3f}; " +
          ", ".join(f"{k} {v:+.3f}" for k, v in rho_within.items()))
    rho_fixed = {}
    for ds in S.DATASET_ORDER:
        vals = []
        for ns, s in cl[cl["dataset"] == ds].groupby("n_start", observed=True):
            if s["gap"].nunique() > 2:
                vals.append(float(sps.spearmanr(s["gap"], s["success"]).statistic))
        rho_fixed[ds] = float(np.mean(vals)) if vals else np.nan
    print("  same, holding n_start fixed: " +
          ", ".join(f"{k} {v:+.3f}" for k, v in rho_fixed.items()))

    macros["start_rho_gap_success_pooled"] = round(float(rho_all), 3)
    for ds in S.DATASETS:
        macros[f"start_rho_gap_success_{ds}"] = round(rho_within[ds], 3)
        macros[f"start_rho_gap_success_fixed_{ds}"] = round(rho_fixed[ds], 3)
        r = cs[cs["dataset"] == ds]
        if len(r):
            macros[f"start_frac_success_cycle1_{ds}"] = round(
                100 * float(r["frac_in_cycle_1"].iloc[0]), 1)
            macros[f"start_median_cycle_success_{ds}"] = float(r["median_cycle"].iloc[0])
    return B, cs, macros


def order_statistic_or_learning(d: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Q3: is the n_start effect a bigger draw from the same pool, or better learning?

    The starting set is random.sample(pool, n_start), so the expected best of the draw is
    a pure order statistic of the pool's score distribution. Computing it from the pool
    directly gives the null: whatever the observed best exceeds it by is not sampling.
    
    Notes:
        - the pool mldex actually built: most stable 30%, default (unstable) sort
        - P(max <= x) = C(#{<=x}, n) / C(N, n); computed on the empirical support
    """
    print("\n[3] n_start: order statistic vs learning")
    sys.path.insert(0, str(S.ROOT))
    from mldex.simulation.data import load_dataset

    rows = []
    for ds in S.DATASETS:
        t = load_dataset(ds)
        y = t["Norm_Score_1"].to_numpy(float)
        g = t["ddg"].to_numpy(float)
        keep = g <= DELTA_EXCL
        y, g = y[keep], g[keep]
        target = R_TOP * float(y.max())
        elig = np.where(y < target)[0]
        order = elig[np.argsort(g[elig])]

        sub = d[d["dataset"] == ds]
        for ns in sorted(sub["n_start"].unique()):
            ns = int(ns)
            cut = max(ns, int(SEED_FRAC * len(order)) + 1)
            pool = y[order[:cut]]
            xs = np.sort(np.unique(pool))
            N = len(pool)
            cnt = np.searchsorted(np.sort(pool), xs, side="right")
            with np.errstate(divide="ignore", invalid="ignore"):
                logc = (spc.gammaln(cnt + 1) - spc.gammaln(cnt - ns + 1)
                        - (spc.gammaln(N + 1) - spc.gammaln(N - ns + 1)))
            cdf = np.where(cnt >= ns, np.exp(logc), 0.0)
            pmf = np.diff(np.concatenate([[0.0], cdf]))
            exp_max = float((xs * pmf).sum())
            obs = sub[sub["n_start"] == ns]["start_best"]
            rows.append({"dataset": ds, "n_start": ns, "pool_size": N,
                         "expected_sample_max": exp_max,
                         "observed_start_best_mean": float(obs.mean()),
                         "residual": float(obs.mean()) - exp_max,
                         "target": float(target),
                         "expected_gap_pp": 100 * (target - exp_max)})
    O = pd.DataFrame(rows)
    for ds in S.DATASET_ORDER:
        s = O[O["dataset"] == ds]
        print(f"  {ds:5s} " + "  ".join(
            f"n{int(r.n_start)}: obs={r.observed_start_best_mean:.3f} "
            f"exp={r.expected_sample_max:.3f}" for r in s.itertuples()))
    macros = {"start_ordstat_max_abs_residual": round(float(O["residual"].abs().max()), 4)}
    return O, macros


def budget_fraction(d: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Feeds B.6.1/B.6.3: the assay budget as a fraction of the library it must search.
    
    Notes:
        - the collinearity claim: at roughly fixed target count, both quantities go as
          1/N
    """
    print("\n[4] budget fraction and its collinearity with target density")
    lp = pd.read_csv(T / "library_properties.csv").set_index("dataset")
    rows = []
    for ds in S.DATASETS:
        n_lib = int(d[d["dataset"] == ds]["n_library"].iloc[0])
        max_assays = int(d["n_start"].max() + S.MAX_CYCLES * d["n_gain"].max())
        n_tgt = int(lp.loc[ds, "n_target_variants_total"])
        n_tgt_kept = n_tgt - int(lp.loc[ds, "n_target_variants_removed_by_filter"])
        rows.append({"dataset": ds, "n_library": n_lib, "max_assays": max_assays,
                     "budget_fraction": max_assays / n_lib,
                     "n_targets_after_filter": n_tgt_kept,
                     "target_density": n_tgt_kept / n_lib,
                     "seed_pool_frac_of_library": SEED_FRAC})
    F = pd.DataFrame(rows).sort_values("n_library")
    print(F.to_string(index=False))
    r_bd = sps.spearmanr(F["budget_fraction"], F["target_density"]).statistic
    print(f"  rho(budget fraction, target density) over the four libraries = {r_bd:+.3f}")
    macros = {"budget_frac_" + r.dataset: round(100 * r.budget_fraction, 1)
              for r in F.itertuples()}
    macros["budget_density_rho"] = round(float(r_bd), 3)
    return F, macros


def main() -> None:
    d = _cycle1()
    print(f"starting-set audit on {len(d):,} runs of the balanced block")

    G = where_campaigns_begin(d)
    B, C, m2 = decided_at_cycle_zero(d)
    O, m3 = order_statistic_or_learning(d)
    F, m4 = budget_fraction(d)

    G.to_csv(T / "starting_set_by_library_nstart.csv", index=False)
    B.to_csv(T / "starting_gap_vs_success.csv", index=False)
    C.to_csv(T / "cycle_of_success.csv", index=False)
    O.to_csv(T / "starting_set_order_statistic.csv", index=False)
    F.to_csv(T / "library_budget_fraction.csv", index=False)

    out = {**m2, **m3, **m4}
    (T / "starting_set_summary.json").write_text(json.dumps(out, indent=2, sort_keys=True))
    print(f"\nwrote 5 tables + starting_set_summary.json ({len(out)} values)")


if __name__ == "__main__":
    main()
