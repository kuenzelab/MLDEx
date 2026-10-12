#!/usr/bin/env python3
# MLDEx - Phase 2 gates 1-3. Decision rules were fixed in analysis/PREREGISTRATION.md (commit
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Phase 2 gates 1-3. Decision rules were fixed in analysis/PREREGISTRATION.md (commit
8d933ee) before this script was written.

Gate 1 (A1)  Does the batch-size effect survive an assay-budget accounting?
Gate 2 (A3)  Does the representation range survive bias correction?
Gate 3 (A4)  How large is the regressor span under the same correction?

Assay accounting. A run measures n_start variants to build its initial training set and
n_gain per completed cycle, so cumulative assays after cycle k is n_start + k*n_gain.
The plateau rule is cycle-defined (10 idle cycles), so a run at n_gain=100 may consume up
to ten times the assays of one at n_gain=10 before the same rule fires. Gate 1 exists to
separate the batch-size effect from that confound.

Notes:
    - Gate 1 — assay-budget accounting
    - Gates 2 and 3 — bias-corrected spans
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


def save(df: pd.DataFrame, name: str) -> pd.DataFrame:
    df.to_csv(T / name, index=False)
    print(f"  wrote results/tables/{name:<48} {len(df):>6,} rows")
    return df


def gate1(runs: pd.DataFrame) -> dict:
    """gate1.
    
    Notes:
        - ---- 1. success within a matched total assay budget
          -----------------------------
        - no cycles affordable at this budget
        - succeeded, and did so without exceeding the budget
        - decision statistic: at each (budget, n_start), does larger n_gain do better?
        - per-budget: is larger better at that budget in a majority of n_start strata?
    """
    print("\n" + "=" * 78)
    print("GATE 1 (A1)  batch size under an assay-budget accounting")
    print("=" * 78)
    d = runs.copy()
    d["assays_used"] = d["n_start"] + d["n_cycles_completed"] * d["n_gain"]
    d["assays_to_success"] = np.where(d["success"] == 1, d["assays_used"], np.nan)

    budgets = [500, 1000, 2000, 4000]
    rows = []
    for B in budgets:
        for ns in S.N_START_PRIMARY:
            if ns >= B:
                continue
            sub = d[(d["n_start"] == ns) & (d["acquisition"] == "greedy")]
            for ng in S.N_GAIN:
                s = sub[sub["n_gain"] == ng]
                if not len(s):
                    continue
                hit = ((s["success"] == 1) & (s["assays_to_success"] <= B)).mean()
                rows.append({"budget": B, "n_start": ns, "n_gain": ng,
                             "n_runs": len(s), "success_within_budget": float(hit),
                             "cycles_affordable": int((B - ns) // ng)})
    bm = pd.DataFrame(rows)
    save(bm, "gate1_budget_matched_success.csv")

    print("\n  success within a matched total assay budget (greedy):")
    print("  budget  n_start " + "".join(f"{g:>9}" for g in S.N_GAIN) + "   best")
    verdicts = []
    for B in budgets:
        for ns in S.N_START_PRIMARY:
            sub = bm[(bm.budget == B) & (bm.n_start == ns)].set_index("n_gain")
            if sub.empty:
                continue
            vals = [sub["success_within_budget"].get(g, np.nan) for g in S.N_GAIN]
            best = S.N_GAIN[int(np.nanargmax(vals))] if not all(np.isnan(vals)) else None
            print(f"  {B:>6}  {ns:>7} " +
                  "".join(f"{100*v:>8.1f}%" if not np.isnan(v) else f"{'-':>9}"
                          for v in vals) + f"   {best}")
            verdicts.append({"budget": B, "n_start": ns, "best_n_gain": best,
                             "largest_is_best": best == 100})
    v = pd.DataFrame(verdicts)
    save(v, "gate1_budget_matched_verdict.csv")

    eff = (d[d["acquisition"] == "greedy"]
           .groupby("n_gain", observed=True)
           .agg(n_runs=("success", "size"), n_success=("success", "sum"),
                total_assays=("assays_used", "sum"),
                median_assays_to_success=("assays_to_success", "median"))
           .reset_index())
    eff["assays_per_success"] = eff["total_assays"] / eff["n_success"]
    eff["success_ratio"] = eff["n_success"] / eff["n_runs"]
    save(eff, "gate1_assay_efficiency.csv")
    print("\n  assay efficiency (greedy):")
    print("  n_gain  success   median assays to hit   assays per success")
    for r in eff.itertuples():
        print(f"  {r.n_gain:>6}  {100*r.success_ratio:>6.1f}%  {r.median_assays_to_success:>18,.0f}"
              f"   {r.assays_per_success:>17,.0f}")

    n_cells = len(v)
    n_large_best = int(v["largest_is_best"].sum())
    frac = n_large_best / n_cells if n_cells else float("nan")
    per_budget = v.groupby("budget")["largest_is_best"].mean()
    budgets_favouring_large = int((per_budget > 0.5).sum())

    print(f"\n  cells where n_gain=100 is best at matched budget: {n_large_best}/{n_cells}"
          f" ({100*frac:.0f} %)")
    print(f"  budgets where large wins in a majority of strata: {budgets_favouring_large}/{len(per_budget)}")
    if budgets_favouring_large >= 3:
        verdict = "survives"
    elif budgets_favouring_large == 0:
        verdict = "fails"
    else:
        verdict = "round-model only"
    print(f"\n  >>> GATE 1 VERDICT: {verdict.upper()}")
    return {"gate1_verdict": verdict,
            "gate1_frac_cells_large_best": frac,
            "gate1_budgets_favouring_large": budgets_favouring_large,
            "gate1_assays_per_success_ngain10": float(eff.loc[eff.n_gain == 10, "assays_per_success"].iloc[0]),
            "gate1_assays_per_success_ngain100": float(eff.loc[eff.n_gain == 100, "assays_per_success"].iloc[0]),
            "gate1_median_assays_ngain10": float(eff.loc[eff.n_gain == 10, "median_assays_to_success"].iloc[0]),
            "gate1_median_assays_ngain100": float(eff.loc[eff.n_gain == 100, "median_assays_to_success"].iloc[0])}


def corrected_span(beta: np.ndarray, se: np.ndarray, label: str) -> dict:
    """Observed span, its CI, the null-expected span, and a shrunken span.

    A max-minus-min over noisily estimated coefficients is upward-biased: the extremes
    are the coefficients whose noise happened to run furthest in each direction. The
    reference level enters as an exact zero and is included in the span.
    
    Notes:
        - null: all true effects equal (to the precision-weighted mean), only noise
          differs
        - empirical-Bayes (James-Stein style) shrinkage toward mu
    """
    b = np.concatenate([[0.0], beta])
    s = np.concatenate([[0.0], se])
    observed = b.max() - b.min()

    draws = RNG.normal(b[None, :], s[None, :], size=(N_BOOT, len(b)))
    span_draws = draws.max(1) - draws.min(1)
    ci = np.percentile(span_draws, [2.5, 97.5])

    w = np.where(s > 0, 1.0 / np.maximum(s, 1e-12) ** 2, 0.0)
    mu = float(np.sum(w * b) / np.sum(w)) if w.sum() else float(b.mean())
    null = RNG.normal(mu, np.maximum(s, 1e-12)[None, :], size=(N_BOOT, len(b)))
    null_span = null.max(1) - null.min(1)
    null_expected = float(null_span.mean())

    tau2 = max(float(np.var(b, ddof=1) - np.mean(s ** 2)), 0.0)
    shrunk = mu + (tau2 / (tau2 + s ** 2)) * (b - mu)
    shrunk_span = float(shrunk.max() - shrunk.min())

    print(f"\n  {label}: k={len(b)} levels (incl. reference)")
    print(f"    observed span        {observed:.3f}   95% CI [{ci[0]:.3f}, {ci[1]:.3f}]")
    print(f"    expected under null  {null_expected:.3f}   (all true effects equal)")
    print(f"    bias-corrected       {max(observed - null_expected, 0.0):.3f}   (observed - null)")
    print(f"    EB-shrunken span     {shrunk_span:.3f}   (tau^2 = {tau2:.4f})")
    return {"k": len(b), "observed": float(observed),
            "ci_lo": float(ci[0]), "ci_hi": float(ci[1]),
            "null_expected": null_expected,
            "bias_corrected": float(max(observed - null_expected, 0.0)),
            "shrunken": shrunk_span, "tau2": float(tau2)}


def gates23() -> dict:
    """gates23.
    
    Notes:
        - Gate 2 rule: corrected span vs 0.9x / 1.1x the doubling contrast
    """
    print("\n" + "=" * 78)
    print("GATES 2 & 3 (A3, A4)  bias-corrected spans vs a batch doubling")
    print("=" * 78)
    g = pd.read_csv(T / "headline_model_coefficients.csv")
    g = g[g["family"] != "intercept"]
    lin = pd.read_csv(T / "glmm_coefficients.csv")
    lin = lin[lin["model"].str.contains("log2 slopes")]
    dbl = lin[lin["term"] == "log2_n_gain"].iloc[0]
    dbl_lo, dbl_hi = float(dbl["ci_lo"]), float(dbl["ci_hi"])
    dbl_b = float(dbl["log_odds"])
    print(f"\n  reference quantity: one doubling of n_gain = {dbl_b:.3f} "
          f"[{dbl_lo:.3f}, {dbl_hi:.3f}]")

    out, rows = {}, []
    for fam, key in (("representation", "repr"), ("regressor", "regr")):
        s = g[g["family"] == fam]
        r = corrected_span(s["log_odds"].to_numpy(), s["se"].to_numpy(), fam)
        r["family"] = fam
        rows.append(r)
        for k, v in r.items():
            if k != "family":
                out[f"span_{key}_{k}"] = v

    save(pd.DataFrame(rows)[["family", "k", "observed", "ci_lo", "ci_hi",
                             "null_expected", "bias_corrected", "shrunken", "tau2"]],
         "gate23_corrected_spans.csv")

    rep = rows[0]
    reg = rows[1]
    c = rep["bias_corrected"]
    if c < 0.90 * dbl_b:
        g2 = "doubling exceeds representation span"
    elif c > 1.10 * dbl_b:
        g2 = "representation span exceeds doubling"
    else:
        g2 = "comparable"
    print(f"\n  >>> GATE 2 VERDICT: {g2}")
    print(f"      corrected representation span {c:.3f} vs doubling {dbl_b:.3f}")

    g3 = ("regressor span is the largest modelling quantity"
          if reg["bias_corrected"] > rep["bias_corrected"]
          else "representation span exceeds regressor span")
    print(f"\n  >>> GATE 3 VERDICT: {g3}")
    print(f"      corrected regressor span {reg['bias_corrected']:.3f} vs "
          f"representation {rep['bias_corrected']:.3f} vs doubling {dbl_b:.3f}")

    out.update({"gate2_verdict": g2, "gate3_verdict": g3,
                "doubling_ngain_log_odds": dbl_b,
                "doubling_ngain_ci_lo": dbl_lo, "doubling_ngain_ci_hi": dbl_hi})

    m = pd.read_csv(T / "success_marginals.csv")
    m = m[m["population"] == "greedy"]
    for fam, col in (("representation", "embedding"), ("regressor", "model")):
        sub = m[m["factor"] == col]
        out[f"span_pp_{fam}"] = float(100 * (sub["success_ratio"].max()
                                             - sub["success_ratio"].min()))
    ng = m[m["factor"] == "n_gain"]
    out["span_pp_n_gain"] = float(100 * (ng["success_ratio"].max()
                                         - ng["success_ratio"].min()))
    print(f"\n  success-rate spans (pp): representation {out['span_pp_representation']:.1f}, "
          f"regressor {out['span_pp_regressor']:.1f}, batch size {out['span_pp_n_gain']:.1f}")
    return out


def main() -> int:
    runs = S.load_runs()
    upd = {}
    upd.update(gate1(runs))
    upd.update(gates23())
    S.write_numbers(population="block", update=upd)
    print(f"\n{len(upd)} gate results written to numbers.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
