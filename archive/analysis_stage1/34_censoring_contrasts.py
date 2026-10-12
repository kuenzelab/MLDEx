#!/usr/bin/env python3
# MLDEx - C7. Censoring sensitivity for the two contrasts that carry headline results
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""C7. Censoring sensitivity for the two contrasts that carry headline results.

\\Ntimeouts\\ runs terminated on the wall-clock limit rather than on the stopping rule, and
this study has so far tested only what that does to the leading-combination ranking
(Table S8). That test covers neither headline. The censoring is not symmetric between arms
--- it concentrates on RASK and on tree ensembles, and within a library it does not fall
equally on greedy and expected improvement --- so a contrast between arms can in principle
be an artefact of which arm was cut off more often.

Three conventions, the same three used for the combination ranking:

  as failure   a censored run counts as not having succeeded. This is the convention used
               throughout the manuscript, and it reimports the stopping rule.
  excluded     a censored run is dropped. This removes the stopping rule and conditions on
               survival, differentially by arm.
  as success   a censored run counts as having succeeded. Deliberately implausible; it is
               the opposite extreme and bounds the answer.

Nothing between the two extremes can move a sign that both extremes agree on, so a contrast
whose sign is the same in the first and third columns is settled with respect to censoring
however the truth actually falls.

Three quantities are tested, in increasing order of what they carry:
  1. the acquisition contrast, expected improvement minus greedy, per library;
  2. the batch contrast at a matched budget, small minus large, per library;
  3. the batch crossover itself --- the sign at each budget and the budget at which it turns.

GFP carries \\NtimeoutsGFP\\ censored runs, so every GFP number here is identical across the
three conventions by construction. That is a check on the code, not a result.

No new simulation. Reads results/derived/{runs,cycles}.parquet.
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
RNG = np.random.default_rng(20260808)
NBOOT = 2000
CONV = ["as failure", "excluded", "as success"]
XBUDGETS = [100, 200, 300, 400]


def load() -> pd.DataFrame:
    r = pd.read_parquet(S.ROOT / "results" / "derived" / "runs.parquet")
    r = r[r["n_start"] <= S.PRIMARY_NSTART_MAX].copy()
    c = pd.read_parquet(S.ROOT / "results" / "derived" / "cycles.parquet",
                        columns=["run_id", "cycle", "best_known_after"])
    m = c.merge(r[["run_id", "target"]], on="run_id")
    hit = (m[m["best_known_after"] >= m["target"]]
           .groupby("run_id")["cycle"].min().rename("hit_cycle"))
    r = r.merge(hit, on="run_id", how="left")
    r["acq_to_win"] = r["n_gain"] * r["hit_cycle"]
    r["timeout"] = r["final_status"].astype(str).str.contains("timeout", case=False,
                                                              na=False)
    return r


def scored(d: pd.DataFrame, conv: str, col: str) -> pd.DataFrame:
    """Apply one censoring convention to an outcome column, returning a scored frame."""
    t = d.copy()
    if conv == "as failure":
        t["y"] = t[col].astype(float)
    elif conv == "as success":
        t["y"] = np.where(t["timeout"], 1.0, t[col].astype(float))
    else:
        t = t[~t["timeout"]].copy()
        t["y"] = t[col].astype(float)
    return t


def paired(t: pd.DataFrame, key: list[str], col: str, a, b) -> tuple[float, float, float]:
    """Cluster-paired difference a minus b, in points, with a bootstrap interval."""
    ga = t[t[col] == a].groupby(key, observed=True)["y"].mean()
    gb = t[t[col] == b].groupby(key, observed=True)["y"].mean()
    dd = 100 * (ga - gb).dropna().to_numpy()
    if len(dd) < 3:
        return float("nan"), float("nan"), float("nan")
    dr = np.array([dd[RNG.integers(0, len(dd), len(dd))].mean() for _ in range(NBOOT)])
    return float(dd.mean()), float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))


def acquisition(d: pd.DataFrame) -> pd.DataFrame:
    print("\n[1] acquisition contrast, expected improvement minus greedy (pp)")
    rows = []
    for conv in CONV:
        t = scored(d, conv, "success")
        for scope in ["pooled"] + list(S.DATASET_ORDER):
            s = t if scope == "pooled" else t[t["dataset"] == scope]
            m, lo, hi = paired(s, ["dataset", "n_start", "n_gain", "seed"],
                               "acquisition", "ei", "greedy")
            rows.append({"contrast": "EI - greedy", "convention": conv, "scope": scope,
                         "diff_pp": m, "ci_lo": lo, "ci_hi": hi,
                         "excludes_zero": bool(lo > 0 or hi < 0), "n_runs": len(s)})
    A = pd.DataFrame(rows)
    print(A.pivot(index="scope", columns="convention", values="diff_pp")[CONV]
          .round(2).to_string())
    return A


def batch_matched(d: pd.DataFrame) -> pd.DataFrame:
    print("\n[2] batch contrast at 400 acquired assays, n_gain 10 minus 100 (pp)")
    d = d.copy()
    d["win400"] = (d["acq_to_win"] <= 400).fillna(False).astype(float)
    rows = []
    for conv in CONV:
        t = scored(d, conv, "win400")
        for scope in ["pooled"] + list(S.DATASET_ORDER):
            s = t if scope == "pooled" else t[t["dataset"] == scope]
            m, lo, hi = paired(s, ["dataset", "n_start", "seed"], "n_gain", 10, 100)
            rows.append({"contrast": "ngain 10 - 100 at 400", "convention": conv,
                         "scope": scope, "diff_pp": m, "ci_lo": lo, "ci_hi": hi,
                         "excludes_zero": bool(lo > 0 or hi < 0), "n_runs": len(s)})
    B = pd.DataFrame(rows)
    print(B.pivot(index="scope", columns="convention", values="diff_pp")[CONV]
          .round(2).to_string())
    return B


def crossover(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n[3] batch crossover under each convention")
    rows = []
    for conv in CONV:
        for B in XBUDGETS:
            dd = d.copy()
            dd["winB"] = (dd["acq_to_win"] <= B).fillna(False).astype(float)
            t = scored(dd, conv, "winB")
            for scope in ["pooled"] + list(S.DATASET_ORDER):
                s = t if scope == "pooled" else t[t["dataset"] == scope]
                m, lo, hi = paired(s, ["dataset", "n_start", "seed"], "n_gain", 10, 100)
                rows.append({"convention": conv, "scope": scope, "budget": B,
                             "diff_pp": m, "ci_lo": lo, "ci_hi": hi,
                             "excludes_zero": bool(lo > 0 or hi < 0)})
    X = pd.DataFrame(rows)
    pts = []
    for (conv, scope), g in X.groupby(["convention", "scope"], observed=True):
        g = g.sort_values("budget")
        x, y = g["budget"].to_numpy(float), g["diff_pp"].to_numpy()
        xc = np.nan
        for i in range(len(y) - 1):
            if y[i] > 0 >= y[i + 1]:
                xc = x[i] + (x[i + 1] - x[i]) * y[i] / (y[i] - y[i + 1])
                break
        pts.append({"convention": conv, "scope": scope, "crossover_assays": xc,
                    "diff_low": y[0], "diff_high": y[-1],
                    "sign_changes": bool(np.nanmin(y) < 0 < np.nanmax(y))})
    P = pd.DataFrame(pts)
    print(P.pivot(index="scope", columns="convention", values="crossover_assays")[CONV]
          .round(0).to_string())
    print("\n  sign changes on every library under every convention: "
          f"{bool(P[P['scope'] != 'pooled']['sign_changes'].all())}")
    return X, P


def main() -> None:
    d = load()
    print(f"censoring sensitivity on {len(d):,} runs, "
          f"{int(d['timeout'].sum()):,} censored")
    A = acquisition(d)
    B = batch_matched(d)
    X, P = crossover(d)

    A.to_csv(T / "censoring_acquisition_contrast.csv", index=False)
    B.to_csv(T / "censoring_batch_contrast.csv", index=False)
    X.to_csv(T / "censoring_crossover_curve.csv", index=False)
    P.to_csv(T / "censoring_crossover_points.csv", index=False)

    def signs_agree(F: pd.DataFrame, val: str = "diff_pp") -> bool:
        p = F.pivot_table(index="scope", columns="convention", values=val)
        return bool((np.sign(p[CONV[0]]) == np.sign(p[CONV[2]])).all())

    _ap = A.pivot(index="scope", columns="convention", values="diff_pp")
    _bp = B.pivot(index="scope", columns="convention", values="diff_pp")
    _xl = X[X["budget"] == XBUDGETS[0]].pivot(index="scope", columns="convention",
                                              values="diff_pp")
    _xh = X[X["budget"] == XBUDGETS[-1]].pivot(index="scope", columns="convention",
                                               values="diff_pp")
    _pp = P.pivot(index="scope", columns="convention", values="crossover_assays")
    macros = {
        "cens_acq_signs_agree": signs_agree(A),
        "cens_batch_signs_agree": signs_agree(B),
        "cens_acq_swing_max": round(float((_ap[CONV].max(1) - _ap[CONV].min(1)).max()), 2),
        "cens_batch_swing_max": round(float((_bp[CONV].max(1) - _bp[CONV].min(1)).max()), 2),
        "cens_acq_phot_min": round(float(_ap.loc["PHOT", CONV].min()), 2),
        "cens_acq_phot_max": round(float(_ap.loc["PHOT", CONV].max()), 2),
        "cens_xover_low_signs_agree": signs_agree(X[X["budget"] == XBUDGETS[0]]),
        "cens_xover_high_signs_agree": signs_agree(X[X["budget"] == XBUDGETS[-1]]),
        "cens_xover_all_change": bool(P[P["scope"] != "pooled"]["sign_changes"].all()),
        "cens_xover_min": round(float(np.nanmin(_pp.drop("pooled").to_numpy())), 0),
        "cens_xover_max": round(float(np.nanmax(_pp.drop("pooled").to_numpy())), 0),
        "cens_xover_pooled_swing": round(float(_pp.loc["pooled", CONV].max()
                                               - _pp.loc["pooled", CONV].min()), 0),
        "cens_n_censored": int(d["timeout"].sum()),
        "cens_n_excluded_pct": round(100 * float(d["timeout"].mean()), 2),
    }
    (T / "censoring_contrasts_summary.json").write_text(json.dumps(macros, indent=2,
                                                                  sort_keys=True))
    print("\n  acquisition sign agrees across the extremes: "
          f"{macros['cens_acq_signs_agree']}")
    print(f"  batch sign agrees across the extremes: {macros['cens_batch_signs_agree']}")
    print(f"  crossover low-budget sign agrees: {macros['cens_xover_low_signs_agree']}, "
          f"high-budget: {macros['cens_xover_high_signs_agree']}")
    print(f"\nwrote 4 tables + censoring_contrasts_summary.json ({len(macros)} values)")


if __name__ == "__main__":
    main()
