#!/usr/bin/env python3
# MLDEx - Gate 1 re-analysis, and the Gate 2/3 estimator fixes
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Gate 1 re-analysis, and the Gate 2/3 estimator fixes.

WHY THIS EXISTS
---------------
The first Gate 1 run returned "SURVIVES" from a table that was not budget-matched. The
40-cycle cap bounds the assays an arm can spend at n_start + 40*n_gain, so a small-batch
arm cannot reach a nominal budget larger than that. Of the 13 (budget, n_start) cells
scored, only the two at B = 500 allowed every arm to spend the full budget; the other
eleven were the original cycle-budget confound expressed in assay units. The verdict is
retracted.

Every gate now carries an explicit validity precondition, checked and recorded before the
decision rule is allowed to fire.

Outputs
-------
gate1_censoring_map.csv        which (budget, n_start, n_gain) cells are spendable
gate1_matched_only.csv         the decision table restricted to valid cells
gate1_assay_curves.csv         success vs cumulative assays, per arm
gate1_common_ceiling.csv       all arms compared where the most-censored arm tops out
gate23_corrected_span_ci.csv   intervals on the corrected spans

Notes:
    - 1. Censoring map — the validity precondition for the budget-matched comparison
    - 4. Gate 2/3 — interval on the corrected span, EB as primary
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

T = S.TABLES
RNG = np.random.default_rng(20260728)
N_BOOT = 20000
CYCLE_CAP = S.MAX_CYCLES


def save(df, name):
    df.to_csv(T / name, index=False)
    print(f"  wrote results/tables/{name:<44} {len(df):>6,} rows")
    return df


def max_spendable(n_start: int, n_gain: int) -> int:
    """Assays an arm can consume before the cycle cap stops it."""
    return n_start + CYCLE_CAP * n_gain


def censoring_map() -> pd.DataFrame:
    rows = []
    for B in (500, 1000, 2000, 4000):
        for ns in S.N_START_PRIMARY:
            if ns >= B:
                continue
            for ng in S.N_GAIN:
                cap = max_spendable(ns, ng)
                rows.append({"budget": B, "n_start": ns, "n_gain": ng,
                             "max_spendable": cap,
                             "spendable": bool(cap >= B),
                             "pct_of_budget": round(100 * min(cap, B) / B, 1)})
    m = pd.DataFrame(rows)
    m["cell_valid"] = m.groupby(["budget", "n_start"])["spendable"].transform("all")
    save(m, "gate1_censoring_map.csv")

    print("\n  assays spendable within the 40-cycle cap (% of nominal budget):")
    print("  budget  n_start " + "".join(f"{g:>10}" for g in S.N_GAIN) + "   cell valid")
    for (B, ns), g in m.groupby(["budget", "n_start"]):
        gi = g.set_index("n_gain")
        cells = "".join(
            (f"{gi.loc[ng,'max_spendable']:>9}✓" if gi.loc[ng, "spendable"]
             else f"{gi.loc[ng,'max_spendable']:>6}({gi.loc[ng,'pct_of_budget']:.0f}%)")
            for ng in S.N_GAIN)
        print(f"  {B:>6}  {ns:>7} {cells}   {'YES' if g['cell_valid'].iloc[0] else 'no'}")
    n_valid = m.groupby(["budget", "n_start"])["cell_valid"].first().sum()
    n_tot = m.groupby(["budget", "n_start"]).ngroups
    print(f"\n  valid cells: {n_valid} of {n_tot}")
    return m


def matched_only(runs: pd.DataFrame, cmap: pd.DataFrame) -> dict:
    d = runs[runs["acquisition"] == "greedy"].copy()
    d["assays_to_success"] = np.where(
        d["success"] == 1, d["n_start"] + d["n_cycles_completed"] * d["n_gain"], np.nan)

    valid = (cmap.groupby(["budget", "n_start"])["cell_valid"].first()
             .reset_index().query("cell_valid"))
    rows = []
    for r in valid.itertuples():
        sub = d[d["n_start"] == r.n_start]
        for ng in S.N_GAIN:
            s = sub[sub["n_gain"] == ng]
            hit = ((s["success"] == 1) & (s["assays_to_success"] <= r.budget)).mean()
            rows.append({"budget": r.budget, "n_start": r.n_start, "n_gain": ng,
                         "n_runs": len(s), "success_within_budget": float(hit)})
    mm = pd.DataFrame(rows)
    save(mm, "gate1_matched_only.csv")

    print("\n  budget-matched success, VALID CELLS ONLY (greedy):")
    print("  budget  n_start " + "".join(f"{g:>9}" for g in S.N_GAIN) + "   argmax")
    argmaxes = []
    for (B, ns), g in mm.groupby(["budget", "n_start"]):
        gi = g.set_index("n_gain")["success_within_budget"]
        best = int(gi.idxmax())
        argmaxes.append(best)
        print(f"  {B:>6}  {ns:>7} " +
              "".join(f"{100*gi[ng]:>8.1f}%" for ng in S.N_GAIN) + f"   {best}")
    return {"argmaxes": argmaxes, "table": mm}


def assay_curves(runs: pd.DataFrame) -> dict:
    d = runs[runs["acquisition"] == "greedy"].copy()
    d["assays_to_success"] = np.where(
        d["success"] == 1, d["n_start"] + d["n_cycles_completed"] * d["n_gain"], np.nan)

    rows = []
    for ns in S.N_START_PRIMARY:
        grid = np.arange(ns, ns + CYCLE_CAP * 100 + 1, 20)
        for ng in S.N_GAIN:
            s = d[(d["n_start"] == ns) & (d["n_gain"] == ng)]
            cap = max_spendable(ns, ng)
            a = s["assays_to_success"].to_numpy()
            n = len(s)
            for A in grid:
                rows.append({"n_start": ns, "n_gain": ng, "assays": int(A),
                             "success_by_assays": float(np.nansum(a <= A) / n),
                             "beyond_cap": bool(A > cap), "n_runs": n})
    cur = pd.DataFrame(rows)
    save(cur, "gate1_assay_curves.csv")

    rows = []
    for ns in S.N_START_PRIMARY:
        ceiling = max_spendable(ns, 10)
        for ng in S.N_GAIN:
            v = cur[(cur.n_start == ns) & (cur.n_gain == ng) & (cur.assays <= ceiling)]
            rows.append({"n_start": ns, "ceiling_assays": ceiling, "n_gain": ng,
                         "success_at_ceiling": float(v["success_by_assays"].max())})
    cc = pd.DataFrame(rows)
    save(cc, "gate1_common_ceiling.csv")

    print("\n  all arms compared at the assay level where n_gain=10 tops out")
    print("  (every arm can reach this level, so the comparison is matched):")
    print("  n_start  ceiling " + "".join(f"{g:>9}" for g in S.N_GAIN) + "   argmax")
    argmaxes = []
    for ns, g in cc.groupby("n_start"):
        gi = g.set_index("n_gain")["success_at_ceiling"]
        best = int(gi.idxmax())
        argmaxes.append(best)
        print(f"  {ns:>7}  {g.ceiling_assays.iloc[0]:>7} " +
              "".join(f"{100*gi[ng]:>8.1f}%" for ng in S.N_GAIN) + f"   {best}")
    return {"argmaxes": argmaxes, "table": cc}


def corrected_span_ci() -> dict:
    """corrected_span_ci.
    
    Notes:
        - bootstrap the WHOLE pipeline: redraw coefficients, recompute EB shrinkage
    """
    g = pd.read_csv(T / "headline_model_coefficients.csv")
    g = g[g["family"] != "intercept"]
    lin = pd.read_csv(T / "glmm_coefficients.csv")
    lin = lin[lin["model"].str.contains("log2 slopes")]
    dbl = lin[lin["term"] == "log2_n_gain"].iloc[0]
    dbl_b, dbl_lo, dbl_hi = (float(dbl["log_odds"]), float(dbl["ci_lo"]),
                             float(dbl["ci_hi"]))

    out, rows = {}, []
    for fam, key in (("representation", "repr"), ("regressor", "regr")):
        s = g[g["family"] == fam]
        b = np.concatenate([[0.0], s["log_odds"].to_numpy()])
        se = np.concatenate([[0.0], s["se"].to_numpy()])

        draws = RNG.normal(b[None, :], se[None, :], size=(N_BOOT, len(b)))
        w = np.where(se > 0, 1.0 / np.maximum(se, 1e-12) ** 2, 0.0)
        mu = (draws * w[None, :]).sum(1) / w.sum()
        tau2 = np.maximum(draws.var(1, ddof=1) - (se ** 2).mean(), 0.0)
        shrunk = mu[:, None] + (tau2[:, None] / (tau2[:, None] + se[None, :] ** 2)) * (
            draws - mu[:, None])
        eb_draws = shrunk.max(1) - shrunk.min(1)
        eb_ci = np.percentile(eb_draws, [2.5, 97.5])

        mu0 = float(np.sum(w * b) / w.sum())
        tau2_0 = max(float(np.var(b, ddof=1) - np.mean(se ** 2)), 0.0)
        eb0 = mu0 + (tau2_0 / (tau2_0 + se ** 2)) * (b - mu0)
        eb_point = float(eb0.max() - eb0.min())

        overlaps = not (eb_ci[0] > dbl_hi or eb_ci[1] < dbl_lo)
        rows.append({"family": fam, "k": len(b),
                     "eb_span": eb_point, "eb_ci_lo": eb_ci[0], "eb_ci_hi": eb_ci[1],
                     "doubling": dbl_b, "doubling_ci_lo": dbl_lo, "doubling_ci_hi": dbl_hi,
                     "ci_overlaps_doubling": overlaps,
                     "eb_exceeds_doubling": eb_point > dbl_b})
        out[f"span_{key}_eb"] = eb_point
        out[f"span_{key}_eb_ci_lo"] = float(eb_ci[0])
        out[f"span_{key}_eb_ci_hi"] = float(eb_ci[1])
        out[f"span_{key}_eb_overlaps_doubling"] = bool(overlaps)

    ci = save(pd.DataFrame(rows), "gate23_corrected_span_ci.csv")
    print("\n  empirical-Bayes spans (primary estimator) with intervals:")
    print(f"  {'family':16}{'EB span':>10}{'95% CI':>22}{'vs doubling':>14}  CI overlap")
    for r in ci.itertuples():
        print(f"  {r.family:16}{r.eb_span:>10.3f}"
              f"{f'[{r.eb_ci_lo:.3f}, {r.eb_ci_hi:.3f}]':>22}"
              f"{'exceeds' if r.eb_exceeds_doubling else 'below':>14}"
              f"  {'YES' if r.ci_overlaps_doubling else 'no'}")
    print(f"  batch doubling  {dbl_b:>10.3f}{f'[{dbl_lo:.3f}, {dbl_hi:.3f}]':>22}")
    return out


def main() -> int:
    print("=" * 78)
    print("GATE 1 RE-ANALYSIS  (previous verdict retracted: precondition violated)")
    print("=" * 78)
    runs = S.load_runs()
    cmap = censoring_map()
    mo = matched_only(runs, cmap)
    ac = assay_curves(runs)

    print("\n" + "=" * 78)
    print("GATE 1 RE-SCORE")
    print("=" * 78)
    all_arg = mo["argmaxes"] + ac["argmaxes"]
    interior = sum(1 for a in all_arg if a in (20, 50))
    largest = sum(1 for a in all_arg if a == 100)
    print(f"  matched comparisons scored: {len(all_arg)}")
    print(f"    argmax at an interior batch size (20 or 50): {interior}")
    print(f"    argmax at the largest batch size (100):      {largest}")
    verdict = ("interior optimum" if interior > largest
               else "largest is best" if largest > interior else "indeterminate")
    print(f"\n  >>> GATE 1 RE-SCORED VERDICT: {verdict.upper()}")

    print("\n" + "=" * 78)
    print("GATES 2 & 3 — EB as primary estimator, with intervals")
    print("=" * 78)
    out = corrected_span_ci()
    out.update({
        "gate1_verdict": verdict,
        "gate1_precondition": "all arms must be able to spend B within the 40-cycle cap",
        "gate1_n_matched_comparisons": len(all_arg),
        "gate1_n_argmax_interior": interior,
        "gate1_n_argmax_largest": largest,
        "gate1_first_verdict_retracted": True,
    })
    S.write_numbers(population="block", update=out)
    print(f"\n{len(out)} results written to numbers.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
