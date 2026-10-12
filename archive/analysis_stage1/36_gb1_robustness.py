#!/usr/bin/env python3
# MLDEx - GB1 as a robustness arm: do the findings survive a change in PREPROCESSING?
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""GB1 as a robustness arm: do the findings survive a change in PREPROCESSING?

GB1 is not a fifth heterogeneity estimate and cannot be one. It has no ddG, so its
population is built by a different rule than the four benchmark libraries -- unfiltered,
uniformly seeded -- and a between-library variance component requires one rule for all
libraries. What that different rule buys instead is a stronger kind of check: the four
libraries share a preprocessing pipeline, so a result reproducing across them shows only
that it survives a change of landscape. GB1 changes the landscape AND the preprocessing at
once. A result that survives both is more robust than one that survives either.

Three signals, in decreasing order of what GB1 can carry:

  1. CROSSOVER. Representation-agnostic, so the descriptor-only grid answers it fully.
     GB1's starting sets are far worse than the filtered libraries' (best seed variant at
     ~12% of library maximum against GFP's ~92%), which is the regime where more rounds
     should pay -- so the crossover shifting to a HIGHER budget would be the mechanism
     confirming itself, not a failure to reproduce.

  2. CONVENTION-DEPENDENCE. A rescoring of the same trajectories, so also fully answerable.
     Does the batch-size effect still move by close to an order of magnitude when the
     resource held fixed changes from rounds to assays?

  3. SEPARABILITY. Only partially answerable here, and the caveat is load-bearing twice
     over. First, every representation in the descriptor grid is cheap, so this tests
     whether combinations separate, NOT the two-orders-of-magnitude "cheap ties expensive"
     claim, until a PLM arm lands. Second, at the study's default endpoint GB1 has exactly
     ONE variant clearing 0.95 x max -- its score distribution is heavily right-skewed --
     so a non-separability verdict there is uninformative by construction rather than
     evidence. The top-0.1% endpoint (150 targets) is the only one on which GB1 can speak
     to finding 3 at all, and both are reported so the difference is visible.

Runs on partial output: the campaign appends per chunk, so this can be read mid-flight.
Every quantity is annotated with the run count behind it.

No new simulation. Reads results/mldex_gb1.csv.

Notes:
    - A contrast between two near-zero success rates is arithmetic, not evidence. The
      earlier
    - both_zero guard caught only the exact-zero case, so once rates crept to 0.4% vs
      2.2% a
    - "crossover" reappeared at an endpoint that still cannot support one. FLOOR is the
      rate the
    - better arm must reach before a difference at that budget is allowed to mean
      anything.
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
RNG = np.random.default_rng(20260809)
NBOOT = 2000
CSV = S.ROOT / "mldex" / "results" / "mldex_gb1.csv"
BUDGETS = [100, 200, 300, 400]
FLOOR_PCT = 5.0
RUN_COLS = ["run_id", "embedding", "model", "n_start", "n_gain", "acquisition",
            "seed", "success", "target", "library_max", "n_library", "final_status"]


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    d = pd.read_csv(CSV)
    runs = d[RUN_COLS].drop_duplicates("run_id").reset_index(drop=True)
    cyc = d[["run_id", "cycle", "best_known_after"]].dropna()
    return runs, cyc


def with_budgets(runs: pd.DataFrame, cyc: pd.DataFrame, target: float) -> pd.DataFrame:
    """Attach the acquisition count at which each run first reached `target`."""
    m = cyc.merge(runs[["run_id", "n_gain"]], on="run_id")
    hit = (m[m["best_known_after"] >= target].groupby("run_id")["cycle"].min()
           .rename("hit_cycle"))
    r = runs.merge(hit, on="run_id", how="left")
    r["acq_to_win"] = r["n_gain"] * r["hit_cycle"]
    return r


def paired(d: pd.DataFrame, key: list[str], col: str, a, b) -> tuple:
    ga = d[d[col] == a].groupby(key, observed=True)["y"].mean()
    gb = d[d[col] == b].groupby(key, observed=True)["y"].mean()
    dd = 100 * (ga - gb).dropna().to_numpy()
    if len(dd) < 3:
        return float("nan"), float("nan"), float("nan"), len(dd)
    dr = np.array([dd[RNG.integers(0, len(dd), len(dd))].mean() for _ in range(NBOOT)])
    return (float(dd.mean()), float(np.percentile(dr, 2.5)),
            float(np.percentile(dr, 97.5)), len(dd))


def signal_crossover(r: pd.DataFrame, label: str = "0.95 x max") -> tuple[pd.DataFrame, float]:
    """The crossover at ONE endpoint. Must be run at both.

    At 0.95 x max GB1 has a single target variant in 149,360, so 400 acquisitions cannot
    reach it whatever the batching: both arms sit at zero and the contrast is undefined
    rather than negative. A crossover cannot appear at an endpoint that admits no successes,
    so an absence there is a property of the endpoint, not of the batch factor. The
    top-0.1% endpoint carries 150 targets and is where the contrast can actually move.
    
    Notes:
        - absolute rates too: a contrast of 0.00 means something very different when
          both
        - A crossover is only meaningful where BOTH bracketing budgets clear the floor.
          If any
        - do not, the endpoint cannot support the claim and no number is returned for it
          --
        - reporting one would repeat, one step further along, exactly the error the
          floor exists
    """
    print(f"\n[1] batch crossover at {label} "
          "(n_gain 10 minus 100, positive = small batch ahead)")
    rows = []
    for B in BUDGETS:
        t = r.assign(y=(r["acq_to_win"] <= B).fillna(False).astype(float))
        m, lo, hi, n = paired(t, ["n_start", "seed"], "n_gain", 10, 100)
        s10 = 100 * float(t[t["n_gain"] == 10]["y"].mean())
        s100 = 100 * float(t[t["n_gain"] == 100]["y"].mean())
        rows.append({"endpoint": label, "budget": B, "diff_pp": m, "ci_lo": lo, "ci_hi": hi,
                     "n_clusters": n, "excludes_zero": bool(lo > 0 or hi < 0),
                     "succ_ngain10_pct": s10, "succ_ngain100_pct": s100,
                     "both_zero": bool(s10 == 0 and s100 == 0),
                     "below_floor": bool(max(s10, s100) < FLOOR_PCT)})
        print(f"  budget {B:4d}: {m:+7.2f} pp ({lo:+.2f} to {hi:+.2f})  "
              f"[g10 {s10:5.1f}% vs g100 {s100:5.1f}%]"
              f"{'  BELOW FLOOR - not interpretable' if rows[-1]['below_floor'] else ''}"
              f"{'  *' if (lo > 0 or hi < 0) and not rows[-1]['below_floor'] else ''}")
    C = pd.DataFrame(rows)
    usable = ~C["below_floor"].to_numpy()
    y = C["diff_pp"].to_numpy()
    x = C["budget"].to_numpy(float)
    xc = float("nan")
    for i in range(len(y) - 1):
        if usable[i] and usable[i + 1] and y[i] > 0 >= y[i + 1]:
            xc = x[i] + (x[i + 1] - x[i]) * y[i] / (y[i] - y[i + 1])
            break
    sign_change = bool(usable.any() and np.nanmin(y[usable]) < 0 < np.nanmax(y[usable]))
    if not usable.any():
        print(f"  crossover: NOT INTERPRETABLE at this endpoint -- every budget has both "
              f"arms below {FLOOR_PCT:.0f}% success")
    else:
        print(f"  crossover: {xc if xc == xc else 'none in range'}"
              f"   sign changes (floor-respecting): {sign_change}"
              f"   [{int(usable.sum())}/{len(usable)} budgets above floor]")
    return C, xc


def signal_convention(r: pd.DataFrame) -> dict:
    """Does the batch effect still depend on which resource is held fixed?"""
    print("\n[2] convention-dependence of the batch effect")
    out = {}
    for lab, y in (("as terminated", r["success"].astype(float)),
                   ("matched at 400", (r["acq_to_win"] <= 400).fillna(False).astype(float))):
        t = r.assign(y=y)
        per = t.groupby("n_gain", observed=True)["y"].mean() * 100
        span = float(per.max() - per.min())
        out[lab] = {"span_pp": span, "by_level": {int(k): round(float(v), 2)
                                                  for k, v in per.items()}}
        print(f"  {lab:15s} span over n_gain = {span:6.2f} pp   " +
              "  ".join(f"{int(k)}:{v:.1f}" for k, v in per.items()))
    a, b = out["as terminated"]["span_pp"], out["matched at 400"]["span_pp"]
    out["ratio"] = max(a, b) / max(min(a, b), 1e-9)
    print(f"  ratio between the two scorings: {out['ratio']:.1f}x")
    return out


def signal_separability(runs: pd.DataFrame, cyc: pd.DataFrame,
                        lib_max: float) -> pd.DataFrame:
    """Pairwise separability of the leading combinations, at BOTH endpoints."""
    print("\n[3] separability of the leading combinations")
    lib = pd.read_csv(S.ROOT / "Data" / "Protein_Gym_Datasets" / "GB1.csv",
                      usecols=["Norm_Score_1"])["Norm_Score_1"]
    rows = []
    for lab, thr, ntar in (
            ("0.95 x max", 0.95 * lib_max, int((lib >= 0.95 * lib.max()).sum())),
            ("top 0.1%", float(np.percentile(lib, 99.9)),
             int((lib >= np.percentile(lib, 99.9)).sum()))):
        r = with_budgets(runs, cyc, thr)
        r["y"] = (r["acq_to_win"] <= 400).fillna(False).astype(float)
        g = r[r["acquisition"] == "greedy"].copy()
        g["combo"] = g["embedding"] + " x " + g["model"]
        per = g.groupby("combo", observed=True)["y"].agg(["mean", "count"])
        per = per[per["count"] >= 3].sort_values("mean", ascending=False)
        top = per.head(15)
        spread = 100 * float(top["mean"].max() - top["mean"].min()) if len(top) else np.nan
        rows.append({"endpoint": lab, "n_targets": ntar, "n_combos": int(len(per)),
                     "best_pct": 100 * float(top["mean"].iloc[0]) if len(top) else np.nan,
                     "worst_of_top": 100 * float(top["mean"].iloc[-1]) if len(top) else np.nan,
                     "spread_pp": spread,
                     "uninformative": bool(ntar <= 2)})
        print(f"  {lab:12s} targets={ntar:5d}  combos={len(per):3d}  "
              f"top-15 spread = {spread:6.2f} pp"
              + ("   << UNINFORMATIVE: one-target endpoint" if ntar <= 2 else ""))
    return pd.DataFrame(rows)


def main() -> None:
    if not CSV.exists():
        print(f"no GB1 results yet at {CSV}")
        return
    runs, cyc = load()
    ok = runs[~runs["final_status"].astype(str).str.startswith("error")]
    print(f"GB1 robustness arm: {len(ok):,} runs "
          f"({runs['embedding'].nunique()} representations, "
          f"{runs['model'].nunique()} regressors) -- PARTIAL if the grid is still running")
    lib_max = float(ok["library_max"].iloc[0])
    tgt = float(ok["target"].iloc[0])
    print(f"  library {int(ok['n_library'].iloc[0]):,} variants (unfiltered), "
          f"target {tgt:.4f} = 0.95 x {lib_max:.4f}")

    lib = pd.read_csv(S.ROOT / "Data" / "Protein_Gym_Datasets" / "GB1.csv",
                      usecols=["Norm_Score_1"])["Norm_Score_1"]
    p999 = float(np.percentile(lib, 99.9))
    r = with_budgets(ok, cyc, tgt)
    C, xc = signal_crossover(r, "0.95 x max")
    r999 = with_budgets(ok, cyc, p999)
    C999, xc999 = signal_crossover(r999, "top 0.1%")
    C = pd.concat([C, C999], ignore_index=True)
    conv = signal_convention(r)
    Sep = signal_separability(ok, cyc, lib_max)

    C.to_csv(T / "gb1_crossover.csv", index=False)
    Sep.to_csv(T / "gb1_separability.csv", index=False)
    out = {"n_runs": int(len(ok)), "crossover_assays": xc,
           "crossover_assays_top01pct": xc999,
           "crossover_sign_changes": bool(np.nanmin(C["diff_pp"]) < 0
                                          < np.nanmax(C["diff_pp"])),
           "convention": conv,
           "separability": Sep.to_dict("records")}
    (T / "gb1_robustness_summary.json").write_text(json.dumps(out, indent=2,
                                                             sort_keys=True, default=str))
    print(f"\nwrote 2 tables + gb1_robustness_summary.json")


if __name__ == "__main__":
    main()
