#!/usr/bin/env python3
# MLDEx - C3. Is the level-count correction itself level-count biased?
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""C3. Is the level-count correction itself level-count biased?

The span over a factor's levels grows in expectation with the number of levels, which
favours the \\Nrepr-level representation over the \\Nregr-level regressor before any data are
seen. This study corrects that by reporting the between-level standard deviation instead.
The correction is only worth having if the replacement statistic is not biased the other
way, and there are three places it could be:

  1. tau^2 = max(var(b) - mean(se^2), 0) is truncated at zero. Truncation biases tau^2
     upward, and the smaller the level count the noisier var(b) and the more often the
     truncation binds -- so the bias should be larger at 9 levels than at 28.
  2. mean(se^2) is averaged over all levels including the reference, which is carried at
     se = 0. That dilutes the subtracted term by a factor (K-1)/K, and the dilution is
     worse at 9 levels than at 28.
  3. The shrinkage factor tau^2/(tau^2 + se^2) is applied per level, so a factor whose
     levels are estimated less precisely is shrunk harder toward its own mean.

All three run in the same direction: they should inflate the estimate at FEW levels, which
means the correction may overshoot -- penalising the 28-level factor relative to the 9-level
one rather than merely removing the span's bias in the opposite direction.

This script measures it rather than arguing it. Level effects are generated exchangeably
with a known common dispersion, the estimated contrasts are given the standard errors the
real fits actually produced, and the study's own estimator is run on the result. Bias is
read off directly, and the quantity that matters -- the regressor-minus-representation
contrast under exact equality of the two dispersions -- has a known truth of zero.

The generative model matches the parameterisation: the fit estimates contrasts against a
reference level, and the study reconstructs the level set as {0, c_2, ..., c_K}. A standard
deviation is shift invariant, so that reconstruction is unbiased for the dispersion of the
underlying level effects; what is not automatic is the treatment of the estimation noise,
which is what the tau^2 subtraction and the shrinkage are for.

No new simulation of campaigns. Reads results/derived/runs.parquet for the SE vectors only.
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
RNG = np.random.default_rng(20260807)
NSIM = 4000
NDRAW = 400
BLOCKS = {"representation": "C(representation)", "regressor": "C(regressor)"}


def estimator(b: np.ndarray, se: np.ndarray, rng) -> tuple[float, float]:
    """The study's own span and between-level SD, verbatim from 25_span_scale_and_clustering.

    b and se are the CONTRASTS; the reference level is prepended at zero with zero standard
    error, exactly as the pipeline does it.
    
    Notes:
        - tau2/(tau2 + se^2) is 0/0 for the reference level, whose se is 0, in any draw
          where the
        - truncation drives tau2 to exactly zero. That happens at 9 levels and
          essentially never
        - at 28, so leaving it as NaN would silently delete the very replicates the
          level-count
        - question is about. The limit as se -> 0 is 1: an exactly-observed level is not
          shrunk.
    """
    b = np.concatenate([[0.0], b])
    se = np.concatenate([[0.0], se])
    d = rng.normal(b[None, :], se[None, :], size=(NDRAW, len(b)))
    w = np.where(se > 0, 1.0 / np.maximum(se, 1e-12) ** 2, 0.0)
    mu = (d * w[None, :]).sum(1) / w.sum()
    tau2 = np.maximum(d.var(1, ddof=1) - (se ** 2).mean(), 0.0)
    den = tau2[:, None] + se[None, :] ** 2
    fac = np.where(se[None, :] == 0.0, 1.0, np.divide(tau2[:, None], den,
                                                      out=np.zeros_like(den),
                                                      where=den > 0))
    sh = mu[:, None] + fac * (d - mu[:, None])
    return float(np.median(sh.max(1) - sh.min(1))), float(np.median(sh.std(1, ddof=1)))


def simulate(se_vec: np.ndarray, tau: float, nsim: int) -> dict:
    """Run the estimator on data whose true between-level dispersion is `tau`."""
    K = len(se_vec) + 1
    rng = np.random.default_rng(RNG.integers(1 << 30))
    spans, sds, truth = np.empty(nsim), np.empty(nsim), np.empty(nsim)
    for i in range(nsim):
        a = rng.normal(0.0, tau, size=K)
        truth[i] = a.std(ddof=1)
        c = a[1:] - a[0]
        chat = c + rng.normal(0.0, se_vec)
        spans[i], sds[i] = estimator(chat, se_vec, rng)
    return {"K": K, "tau": tau, "mean_true_sd": float(truth.mean()),
            "mean_est_sd": float(sds.mean()), "mean_est_span": float(spans.mean()),
            "bias_sd": float((sds - truth).mean()),
            "rel_bias_sd": float((sds - truth).mean() / tau),
            "bias_sd_lo": float(np.percentile(sds - truth, 2.5)),
            "bias_sd_hi": float(np.percentile(sds - truth, 97.5)),
            "span_over_tau": float(spans.mean() / tau)}


def main() -> None:
    """main.
    
    Notes:
        - the real standard-error vectors and the tau each factor actually shows
        - The load-bearing question: under EXACT equality of the two dispersions, what
          does the
        - Does any of this reach the non-separability of the fifteen leading
          combinations?
        - That test is an exact binomial on discordant pairs of raw outcomes, so the
          level-count
        - correction cannot enter it directly. It can enter indirectly, by changing
          WHICH fifteen
        - are selected, since selection is on the observed point estimate. Checked
          rather than
        - asserted, and the direction is checked too: shrinkage pulls estimates
          together, so it
    """
    strat = __import__("11_stratified")
    prep = __import__("23_interaction_and_scale")._prep

    runs = S.load_runs()
    runs = runs[runs["n_start"] <= S.PRIMARY_NSTART_MAX]
    d = prep(runs)
    print(f"shrinkage-bias simulation, {NSIM} replicates per cell")

    real = {}
    for ds in [None] + S.DATASET_ORDER:
        name = "pooled" if ds is None else ds
        m = strat.fit_library(d, ds)
        p, se = m.params, m.bse
        for lab, pre in BLOCKS.items():
            ss = np.array([se[i] for i in p.index if i.startswith(pre)])
            bb = np.array([p[i] for i in p.index if i.startswith(pre)])
            bb0 = np.concatenate([[0.0], bb])
            ss0 = np.concatenate([[0.0], ss])
            tau = float(np.sqrt(max(bb0.var(ddof=1) - (ss0 ** 2).mean(), 1e-6)))
            real[(name, lab)] = (ss, tau)
        print(f"    fitted {name}", flush=True)

    rows = []
    for (name, lab), (ss, tau) in real.items():
        r = simulate(ss, tau, NSIM)
        r.update({"stratum": name, "factor": lab, "n_levels": len(ss) + 1,
                  "median_se": float(np.median(ss))})
        rows.append(r)
        print(f"  {name:7s} {lab:15s} K={r['K']:3d} tau={tau:.3f}  "
              f"est SD={r['mean_est_sd']:.3f} vs true {r['mean_true_sd']:.3f}  "
              f"bias {r['bias_sd']:+.4f} ({100*r['rel_bias_sd']:+.1f}% of tau)  "
              f"span/tau={r['span_over_tau']:.2f}", flush=True)

    B = pd.DataFrame(rows)

    print("\n  contrast under exact equality of the two dispersions (truth = 0):")
    crows = []
    for name in ["pooled"] + list(S.DATASET_ORDER):
        ss_r, tau_r = real[(name, "representation")]
        ss_g, tau_g = real[(name, "regressor")]
        tau_common = float(np.sqrt((tau_r ** 2 + tau_g ** 2) / 2))
        a = simulate(ss_r, tau_common, NSIM)
        b = simulate(ss_g, tau_common, NSIM)
        dsd = b["mean_est_sd"] - a["mean_est_sd"]
        dspan = b["mean_est_span"] - a["mean_est_span"]
        crows.append({"stratum": name, "tau_common": tau_common,
                      "sd_repr": a["mean_est_sd"], "sd_regr": b["mean_est_sd"],
                      "sd_diff_under_equality": dsd,
                      "span_repr": a["mean_est_span"], "span_regr": b["mean_est_span"],
                      "span_diff_under_equality": dspan,
                      "sd_diff_rel": dsd / tau_common, "span_diff_rel": dspan / tau_common})
        print(f"  {name:7s} tau={tau_common:.3f}   SD contrast {dsd:+.4f} "
              f"({100*dsd/tau_common:+.1f}% of tau)   "
              f"span contrast {dspan:+.4f} ({100*dspan/tau_common:+.1f}%)", flush=True)

    C = pd.DataFrame(crows)

    print("\n  effect on the leading-combination comparison:")
    g = runs[runs["acquisition"] == "greedy"].copy()
    g["combo"] = g["embedding"].astype(str) + " x " + g["model"].astype(str)
    g["scen"] = g[["dataset", "n_start", "n_gain", "seed"]].astype(str).agg("|".join, axis=1)
    per = g.groupby(["combo", "scen"], observed=True)["success"].mean().reset_index()
    agg = per.groupby("combo", observed=True)["success"].agg(["mean", "sem", "count"])
    pv, sev = agg["mean"].to_numpy(), agg["sem"].to_numpy()
    w = 1.0 / np.maximum(sev, 1e-12) ** 2
    mu0 = float((w * pv).sum() / w.sum())
    tau2 = max(float(pv.var(ddof=1) - (sev ** 2).mean()), 0.0)
    shr = mu0 + (tau2 / (tau2 + sev ** 2)) * (pv - mu0)
    agg["shrunk"] = shr
    raw15 = set(agg["mean"].nlargest(15).index)
    shr15 = set(agg["shrunk"].nlargest(15).index)
    mn = pd.read_csv(T / "mcnemar_top15_greedy.csv")
    spread_raw = 100 * (agg.loc[list(raw15), "mean"].max() - agg.loc[list(raw15), "mean"].min())
    spread_shr = 100 * (agg.loc[list(shr15), "shrunk"].max()
                        - agg.loc[list(shr15), "shrunk"].min())
    same = raw15 == shr15
    print(f"    top-15 by raw vs shrunk estimate: {'identical' if same else 'differs'} "
          f"({len(raw15 & shr15)}/15 shared)")
    print(f"    spread within the set: raw {spread_raw:.1f} pp -> shrunk {spread_shr:.1f} pp "
          f"(shrinkage factor {spread_shr / spread_raw:.2f})")
    print(f"    Holm-significant pairs among the fifteen: "
          f"{int(mn['significant_holm_0.05'].sum())} of {len(mn)}")
    macros_sep = {
        "shrink_top15_shared": int(len(raw15 & shr15)),
        "shrink_top15_identical": bool(same),
        "shrink_top15_spread_raw_pp": round(float(spread_raw), 2),
        "shrink_top15_spread_shrunk_pp": round(float(spread_shr), 2),
        "shrink_top15_contraction": round(float(spread_shr / spread_raw), 3),
        "shrink_top15_n_sig": int(mn["significant_holm_0.05"].sum()),
        "shrink_top15_n_pairs": int(len(mn)),
    }
    B.to_csv(T / "shrinkage_bias_by_factor.csv", index=False)
    C.to_csv(T / "shrinkage_bias_contrast.csv", index=False)

    _rk = B[B["factor"] == "representation"]["rel_bias_sd"]
    _gk = B[B["factor"] == "regressor"]["rel_bias_sd"]
    macros = {
        "shrink_nsim": NSIM,
        "shrink_bias_repr_pct": round(100 * float(_rk.mean()), 1),
        "shrink_bias_regr_pct": round(100 * float(_gk.mean()), 1),
        "shrink_bias_max_pct": round(100 * float(B["rel_bias_sd"].abs().max()), 1),
        "shrink_k_repr": int(B[B["factor"] == "representation"]["K"].iloc[0]),
        "shrink_k_regr": int(B[B["factor"] == "regressor"]["K"].iloc[0]),
        "shrink_sd_contrast_pooled": round(float(
            C[C["stratum"] == "pooled"]["sd_diff_under_equality"].iloc[0]), 4),
        "shrink_span_contrast_pooled": round(float(
            C[C["stratum"] == "pooled"]["span_diff_under_equality"].iloc[0]), 4),
        "shrink_sd_contrast_max": round(float(
            C["sd_diff_under_equality"].abs().max()), 4),
        "shrink_span_contrast_max": round(float(
            C["span_diff_under_equality"].abs().max()), 4),
        "shrink_sd_contrast_rask": round(float(
            C[C["stratum"] == "RASK"]["sd_diff_under_equality"].iloc[0]), 4),
        "shrink_span_over_sd_bias": round(float(
            C["span_diff_under_equality"].abs().max()
            / max(C["sd_diff_under_equality"].abs().max(), 1e-9)), 1),
    }
    macros.update(macros_sep)
    (T / "shrinkage_bias_summary.json").write_text(json.dumps(macros, indent=2,
                                                             sort_keys=True))
    print(f"\nwrote 2 tables + shrinkage_bias_summary.json ({len(macros)} values)")


if __name__ == "__main__":
    main()
