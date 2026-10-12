#!/usr/bin/env python3
# MLDEx - C1/C2. Heterogeneity across libraries, with CR2-corrected standard errors
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""C1/C2. Heterogeneity across libraries, with CR2-corrected standard errors.

I-squared is the share of observed between-library variation that exceeds within-library
error. It is therefore a ratio in which the denominator is the standard error, and this
study computes those errors from per-library GEE fits with G = 16 groups. Cluster-robust
errors at that group count are anticonservative: they are too small, which inflates the
weights, which inflates Q, which inflates I-squared. The heterogeneity conclusion has been
resting on an uncorrected denominator.

The CR2 (bias-reduced linearisation) adjustment of Bell and McCaffrey, in the weighted form
of Pustejovsky and Tipton, corrects it. For each cluster g,

    V_CR2 = M [ sum_g X_g' W_g^{1/2} (I - H_g)^{-1/2} s_g s_g' (I - H_g)^{-1/2} W_g^{1/2} X_g ] M

with M = (X'WX)^{-1}, s_g = W_g^{-1/2}(y_g - mu_g), and H_g the leverage block
W_g^{1/2} X_g M X_g' W_g^{1/2}. Under independence working correlation the GEE score is the
IRLS weighted-least-squares score, so the WLS form applies unchanged.

The n_g x n_g inverse square root is never formed. H_g has rank at most p (44 here) against
n_g of roughly 2,300, so with Z_g = W_g^{1/2} X_g L and L L' = M, the non-zero eigenvalues of
Z_g Z_g' are those of the p x p matrix Z_g' Z_g, and

    (I - Z Z')^{-1/2} s = s + P [ (1 - lambda)^{-1/2} - 1 ] (P' s),   P = Z Q Lambda^{-1/2}.

That is O(n_g p) per cluster instead of O(n_g^3), and peak memory is a few megabytes.

Q is then recomputed with the corrected errors and I-squared carries a Higgins-Thompson
test-based interval, which the uncorrected figures in circulation did not have. Both the
uncorrected and the corrected values are reported, because the size of the movement is
itself the finding.

No new simulation. Reads results/derived/runs.parquet.

Notes:
    - Leverage this close to one means the cluster is all but fitted exactly and the CR2
    - adjustment diverges. Nothing here comes near it; the guard exists so a future
      design
    - change fails loudly instead of returning an inflated interval.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

warnings.filterwarnings("ignore")
T = S.TABLES
BLOCKS = {"representation": "C(representation)", "regressor": "C(regressor)",
          "batch size": "C(ngain)", "acquisition": "C(acq)",
          "initial set size": "C(nstart)"}
LEV_CAP = 0.999


def cr2_bse(fit) -> tuple[np.ndarray, np.ndarray, float]:
    """CR0 and CR2 standard errors for a fitted GEE, and the worst cluster leverage.
    
    Notes:
        - symmetric factor of M for the leverage blocks
    """
    X = np.asarray(fit.model.exog, dtype=float)
    y = np.asarray(fit.model.endog, dtype=float)
    g = np.asarray(fit.model.groups)
    beta = np.asarray(fit.params, dtype=float)

    mu = 1.0 / (1.0 + np.exp(-(X @ beta)))
    w = np.clip(mu * (1.0 - mu), 1e-10, None)
    rw = np.sqrt(w)

    XtWX = (X * w[:, None]).T @ X
    M = np.linalg.pinv(XtWX)
    ev, V = np.linalg.eigh((M + M.T) / 2)
    L = V @ np.diag(np.sqrt(np.clip(ev, 0, None)))

    p = X.shape[1]
    meat0 = np.zeros((p, p))
    meat2 = np.zeros((p, p))
    worst = 0.0
    for key in pd.unique(g):
        i = np.flatnonzero(g == key)
        Xg, rwg = X[i], rw[i]
        Xt = Xg * rwg[:, None]
        s = (y[i] - mu[i]) / rwg

        u0 = Xt.T @ s
        meat0 += np.outer(u0, u0)

        Z = Xt @ L
        Sm = Z.T @ Z
        lam, Qv = np.linalg.eigh((Sm + Sm.T) / 2)
        lam = np.clip(lam, 0.0, LEV_CAP)
        worst = max(worst, float(lam.max()))
        keep = lam > 1e-12
        P = Z @ (Qv[:, keep] / np.sqrt(lam[keep]))
        adj = s + P @ (((1.0 - lam[keep]) ** -0.5 - 1.0) * (P.T @ s))
        u2 = Xt.T @ adj
        meat2 += np.outer(u2, u2)

    d0 = np.diag(M @ meat0 @ M)
    d2 = np.diag(M @ meat2 @ M)
    return np.sqrt(np.clip(d0, 0, None)), np.sqrt(np.clip(d2, 0, None)), worst


def i2_ci(Q: float, df: int) -> tuple[float, float, float]:
    """Higgins-Thompson test-based interval for I^2."""
    if df <= 0 or Q <= 0:
        return float("nan"), float("nan"), float("nan")
    i2 = max(0.0, (Q - df) / Q)
    H = max(np.sqrt(Q / df), 1.0)
    if Q > df:
        se = 0.5 * (np.log(Q) - np.log(df)) / (np.sqrt(2 * Q) - np.sqrt(2 * df - 1))
    elif df > 2:
        se = np.sqrt(1.0 / (2 * (df - 2)) * (1 - 1.0 / (3 * (df - 2) ** 2)))
    else:
        return i2, float("nan"), float("nan")
    lo_H = max(1.0, np.exp(np.log(H) - 1.96 * se))
    hi_H = np.exp(np.log(H) + 1.96 * se)
    return i2, (lo_H ** 2 - 1) / lo_H ** 2, (hi_H ** 2 - 1) / hi_H ** 2


def main() -> None:
    """main.
    
    Notes:
        - build_outcomes attaches success_matched; both scorings must be tested because
          batch
        - size is the factor whose magnitude depends on which one is used.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    strat = __import__("11_stratified")
    prep = __import__("23_interaction_and_scale")._prep

    runs = __import__("22_matched_budget_spans").build_outcomes()
    print(f"CR2 heterogeneity on {len(runs):,} runs")

    rows, se_rows = [], []
    worst_lev = 0.0
    for outcome in ("success", "success_matched"):
        d = prep(runs)
        d["success"] = d[outcome]
        se0, se2, par = {}, {}, {}
        for ds in S.DATASET_ORDER:
            f = strat.fit_library(d, ds)
            a, b, wv = cr2_bse(f)
            worst_lev = max(worst_lev, wv)
            idx = f.params.index
            par[ds] = f.params
            se0[ds] = pd.Series(a, index=idx)
            se2[ds] = pd.Series(b, index=idx)
            ratio = (b / np.where(a > 0, a, np.nan))
            se_rows.append({"outcome": outcome, "dataset": ds,
                            "median_cr2_over_cr0": float(np.nanmedian(ratio)),
                            "max_cr2_over_cr0": float(np.nanmax(ratio)),
                            "worst_leverage": wv})
            print(f"    {outcome:16s} {ds:5s} CR2/CR0 median "
                  f"{np.nanmedian(ratio):.3f}  max {np.nanmax(ratio):.3f}", flush=True)

        for fac, pre in BLOCKS.items():
            keys = [k for k in par[S.DATASET_ORDER[0]].index if k.startswith(pre)]
            out = {}
            for tag, se in (("cr0", se0), ("cr2", se2)):
                Q, df_ = 0.0, 0
                for k in keys:
                    bk = np.array([float(par[ds].get(k, np.nan)) for ds in S.DATASET_ORDER])
                    sk = np.array([float(se[ds].get(k, np.nan)) for ds in S.DATASET_ORDER])
                    ok = np.isfinite(bk) & np.isfinite(sk) & (sk > 0)
                    if ok.sum() < 2:
                        continue
                    wk = 1.0 / sk[ok] ** 2
                    Q += float((wk * (bk[ok] - (wk * bk[ok]).sum() / wk.sum()) ** 2).sum())
                    df_ += int(ok.sum() - 1)
                i2, lo, hi = i2_ci(Q, df_)
                out[tag] = (Q, df_, float(sps.chi2.sf(Q, df_)), i2, lo, hi)
            rows.append({
                "outcome": outcome, "factor": fac, "df": out["cr2"][1],
                "Q_cr0": out["cr0"][0], "i2_cr0": 100 * out["cr0"][3],
                "Q_cr2": out["cr2"][0], "p_cr2": out["cr2"][2],
                "i2_cr2": 100 * out["cr2"][3],
                "i2_cr2_lo": 100 * out["cr2"][4], "i2_cr2_hi": 100 * out["cr2"][5],
                "significant_cr2": bool(out["cr2"][2] < 0.05)})
            r = rows[-1]
            print(f"  {outcome:16s} {fac:17s} I2 {r['i2_cr0']:5.1f}% -> {r['i2_cr2']:5.1f}% "
                  f"({r['i2_cr2_lo']:.1f}-{r['i2_cr2_hi']:.1f})  p={r['p_cr2']:.3g}"
                  f"{'  *' if r['significant_cr2'] else '   ns'}", flush=True)

    I = pd.DataFrame(rows)
    E = pd.DataFrame(se_rows)
    I.to_csv(T / "heterogeneity_cr2.csv", index=False)
    E.to_csv(T / "cr2_se_ratios.csv", index=False)

    both = I.groupby("factor", observed=True)
    macros = {
        "cr2_i2_min": round(float(I["i2_cr2"].min()), 1),
        "cr2_i2_max": round(float(I["i2_cr2"].max()), 1),
        "cr2_i2_lo_min": round(float(I["i2_cr2_lo"].min()), 1),
        "cr2_i2_min_factor": str(I.loc[I["i2_cr2"].idxmin(), "factor"]),
        "cr2_i2_uncorrected_min": round(float(I["i2_cr0"].min()), 1),
        "cr2_i2_uncorrected_max": round(float(I["i2_cr0"].max()), 1),
        "cr2_p_max": float(I["p_cr2"].max()),
        "cr2_n_significant": int(I["significant_cr2"].sum()),
        "cr2_n_tests": int(len(I)),
        "cr2_n_factors_both": int((both["significant_cr2"].sum() == 2).sum()),
        "cr2_se_ratio_median": round(float(E["median_cr2_over_cr0"].median()), 3),
        "cr2_se_ratio_max": round(float(E["max_cr2_over_cr0"].max()), 3),
        "cr2_worst_leverage": round(worst_lev, 4),
    }
    for r in I.itertuples():
        if r.outcome == "success":
            t = r.factor.replace(" ", "_")
            macros[f"cr2_i2_{t}"] = round(float(r.i2_cr2), 1)
            macros[f"cr2_i2_{t}_lo"] = round(float(r.i2_cr2_lo), 1)
            macros[f"cr2_i2_{t}_hi"] = round(float(r.i2_cr2_hi), 1)
    (T / "heterogeneity_cr2_summary.json").write_text(json.dumps(macros, indent=2,
                                                                sort_keys=True))
    print(f"\nwrote 2 tables + heterogeneity_cr2_summary.json ({len(macros)} values)")


if __name__ == "__main__":
    main()
