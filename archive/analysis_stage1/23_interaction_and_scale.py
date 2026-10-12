#!/usr/bin/env python3
# MLDEx - B.2 library x factor interaction, and B.3.1 the same contrasts on a collapsible scale
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""B.2 library x factor interaction, and B.3.1 the same contrasts on a collapsible scale.

B.2. The pooled GEE is purely additive, so it cannot express the fact --- established
     within libraries --- that the factor ordering differs between them. Heterogeneity is
     tested meta-analytically, by Cochran's Q over the four per-library fits, because the
     pooled interaction Wald is rank deficient on the representation block and returns
     nonsense. Batch size is tested under BOTH scorings of the outcome, because it is the
     one factor whose span depends on the scoring; if its heterogeneity is significant under
     one and not the other, that is a further instance of the same result.

B.3.1. Log-odds are non-collapsible: pooling strata with baselines as far apart as these
     attenuates a coefficient even under exact homogeneity, so a difference of spans on the
     log-odds scale is consistent with both the stated explanation and the textbook null.
     The surviving claim from Conclusion 2 --- regressor span above representation span
     pooled and on YAP1, below it on RASK --- is therefore retested on the risk-difference
     scale by marginal standardisation of the fitted model, which is collapsible.

     Fitted on the matched-budget outcome only. Collapsibility is orthogonal to the scoring
     question, and the contrast at issue involves no batch factor.

No new simulation. Reads results/derived/{runs,cycles}.parquet.
"""

from __future__ import annotations

import importlib.util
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
RNG = np.random.default_rng(20260730)
N_DRAW = 2000
N_STD = 20_000
CHUNK = 100


def _expit(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -700, 700)))


def _load_mod(name: str):
    p = Path(__file__).resolve().parent / name
    spec = importlib.util.spec_from_file_location("_m_" + name[:2], p)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def _prep(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["scenario"] = d[["dataset", "n_start", "n_gain"]].astype(str).agg("|".join, axis=1)
    d["representation"] = pd.Categorical(
        d["embedding"], categories=["one_hot"] + [e for e in S.EMBEDDINGS if e != "one_hot"])
    d["regressor"] = pd.Categorical(
        d["model"], categories=["linear"] + [m for m in S.MODELS if m != "linear"])
    d["acq"] = pd.Categorical(d["acquisition"], categories=["greedy", "ei", "random"])
    d["ngain"] = pd.Categorical(d["n_gain"], categories=S.N_GAIN)
    d["nstart"] = pd.Categorical(d["n_start"], categories=S.N_START_PRIMARY)
    return d


def b2_interactions(strat, runs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Heterogeneity of each factor's effects across libraries.

    A single pooled model with library x factor interaction terms is the obvious test and
    is not usable here: the representation block carries 63 interaction terms whose
    cluster-robust covariance is rank deficient, and the Wald statistic it produces is
    numerically meaningless (1.6e13 on one scoring, negative on the other). The
    meta-analytic form of the same question inverts nothing large: fit the model separately
    in each library and ask, for each coefficient, whether the four estimates are
    consistent with one common value. That is Cochran's Q summed over a factor's levels,
    with I^2 the share of observed variation not attributable to within-library error.

    Batch size is tested under both scorings, since it is the one factor whose span depends
    on the scoring.
    """
    print("\n[B.2] heterogeneity of factor effects across libraries (Cochran's Q)")
    rows, macros = [], {}
    blocks = {"representation": "C(representation)", "regressor": "C(regressor)",
              "batch size": "C(ngain)", "acquisition": "C(acq)",
              "initial set size": "C(nstart)"}
    for outcome in ("success", "success_matched"):
        d = _prep(runs)
        d["success"] = d[outcome]
        fits = {}
        for ds in S.DATASET_ORDER:
            fits[ds] = strat.fit_library(d, ds)
            print(f"    fitted {ds} on {outcome}", flush=True)
        for fac, pre in blocks.items():
            keys = [k for k in fits[S.DATASET_ORDER[0]].params.index if k.startswith(pre)]
            Q, df_ = 0.0, 0
            for k in keys:
                b = np.array([float(fits[ds].params.get(k, np.nan)) for ds in S.DATASET_ORDER])
                se = np.array([float(fits[ds].bse.get(k, np.nan)) for ds in S.DATASET_ORDER])
                ok = np.isfinite(b) & np.isfinite(se) & (se > 0)
                if ok.sum() < 2:
                    continue
                w = 1.0 / se[ok] ** 2
                bbar = float((w * b[ok]).sum() / w.sum())
                Q += float((w * (b[ok] - bbar) ** 2).sum())
                df_ += int(ok.sum() - 1)
            p = float(sps.chi2.sf(Q, df_)) if df_ > 0 else float("nan")
            i2 = max(0.0, (Q - df_) / Q) if Q > 0 else 0.0
            rows.append({"outcome": outcome, "factor": fac, "n_levels": len(keys) + 1,
                         "cochran_Q": Q, "df": df_, "p_value": p, "i_squared": i2,
                         "significant": bool(p < 0.05)})
            print(f"  {outcome:16s} {fac:17s} Q={Q:9.1f} df={df_:3d} "
                  f"p={p:.3g}  I2={100*i2:5.1f}%{'  *' if p < 0.05 else ''}", flush=True)
        del fits
    I = pd.DataFrame(rows)
    for r in I.itertuples():
        tag = r.factor.replace(" ", "_")
        macros[f"inter_p_{tag}_{r.outcome}"] = float(r.p_value)
        macros[f"inter_i2_{tag}_{r.outcome}"] = round(100 * float(r.i_squared), 1)
    ng = I[I["factor"] == "batch size"]
    macros["inter_batch_agrees"] = bool(ng["significant"].nunique() == 1)
    return I, macros


def _eb_shrink(draws: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Empirical-Bayes shrinkage of coefficient draws within one factor block."""
    w = np.where(se > 0, 1.0 / np.maximum(se, 1e-12) ** 2, 0.0)
    mu = (draws * w[None, :]).sum(1) / w.sum()
    tau2 = np.maximum(draws.var(1, ddof=1) - (se ** 2).mean(), 0.0)
    return mu[:, None] + (tau2[:, None] / (tau2[:, None] + se[None, :] ** 2)) \
        * (draws - mu[:, None])


def b31_risk_difference(strat, runs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Factor spans on the collapsible risk-difference scale, by marginal standardisation.

    For each coefficient draw and each level of the factor, every observation is set to
    that level, the fitted probability is averaged over the empirical distribution of all
    other covariates, and the span is the range of those averages. That is a difference of
    marginal risks, which is collapsible, rather than of conditional log-odds, which is not.

    Memory discipline matters here and an earlier version of this function did not have it.
    The naive form materialises an (n_obs x n_draw) matrix per level: at 124,412 runs and
    4,000 draws that is 4 GB each and roughly twenty-five of them, which is enough to take a
    workstation down. Two bounds fix it and neither costs accuracy worth having. The
    standardisation population is capped at N_STD rows drawn once without replacement --- a
    mean over 20,000 rows has a Monte Carlo error far below the coefficient uncertainty the
    interval is reporting --- and the draws are processed in chunks of CHUNK, with only the
    per-level means accumulated. Peak working set is N_STD x CHUNK x 8 bytes, about 16 MB.
    
    Notes:
        - A range over levels is biased by how many levels there are (B.3.2), and the
        - risk-difference scale inherits that bias exactly as the log-odds scale does:
        - carried so the contrast can be read on the scale-free one.
        - scale-free in level count
    """
    print("\n[B.3.1] spans on the risk-difference scale (matched-budget outcome)")
    rows, macros = [], {}
    d0 = _prep(runs)
    d0["success"] = d0["success_matched"]
    for ds in [None] + S.DATASET_ORDER:
        name = "pooled" if ds is None else ds
        m = strat.fit_library(d0, ds)
        X = np.asarray(m.model.exog, dtype=float)
        names = list(m.model.exog_names)
        se = m.bse.to_numpy()
        if len(X) > N_STD:
            sel = RNG.choice(len(X), N_STD, replace=False)
            X = X[sel]
        draws = RNG.normal(m.params.to_numpy()[None, :], se[None, :],
                           size=(N_DRAW, len(se)))
        for pre in ("C(representation)", "C(regressor)"):
            col = [i for i, k in enumerate(names) if k.startswith(pre)]
            if col:
                draws[:, col] = _eb_shrink(draws[:, col], se[col])
        span, sd = {}, {}
        for pre, lab in (("C(representation)", "representation"),
                         ("C(regressor)", "regressor")):
            col = [i for i, k in enumerate(names) if k.startswith(pre)]
            if not col:
                continue
            Xb = X.copy()
            Xb[:, col] = 0.0
            R = np.empty((len(col) + 1, N_DRAW), dtype=float)
            for lo_ in range(0, N_DRAW, CHUNK):
                hi_ = min(lo_ + CHUNK, N_DRAW)
                eta0 = Xb @ draws[lo_:hi_].T
                R[0, lo_:hi_] = _expit(eta0).mean(0)
                for j, c in enumerate(col, start=1):
                    R[j, lo_:hi_] = _expit(eta0 + draws[lo_:hi_, c][None, :]).mean(0)
                del eta0
            span[lab] = 100 * (R.max(0) - R.min(0))
            sd[lab] = 100 * R.std(0, ddof=1)
            lo, hi = np.percentile(span[lab], [2.5, 97.5])
            slo, shi = np.percentile(sd[lab], [2.5, 97.5])
            rows.append({"stratum": name, "quantity": lab, "scale": "risk difference",
                         "span_pp": float(np.median(span[lab])),
                         "ci_lo": float(lo), "ci_hi": float(hi),
                         "between_level_sd_pp": float(np.median(sd[lab])),
                         "sd_lo": float(slo), "sd_hi": float(shi)})
        dd = span["regressor"] - span["representation"]
        ds_ = sd["regressor"] - sd["representation"]
        lo, hi = np.percentile(dd, [2.5, 97.5])
        slo, shi = np.percentile(ds_, [2.5, 97.5])
        rows.append({"stratum": name, "quantity": "regressor - representation",
                     "scale": "risk difference", "span_pp": float(np.median(dd)),
                     "ci_lo": float(lo), "ci_hi": float(hi),
                     "between_level_sd_pp": float(np.median(ds_)),
                     "sd_lo": float(slo), "sd_hi": float(shi)})
        macros[f"rdsd_regr_minus_repr_{name}"] = round(float(np.median(ds_)), 2)
        macros[f"rdsd_regr_minus_repr_lo_{name}"] = round(float(slo), 2)
        macros[f"rdsd_regr_minus_repr_hi_{name}"] = round(float(shi), 2)
        macros[f"rdsd_regr_minus_repr_excl0_{name}"] = bool(slo > 0 or shi < 0)
        macros[f"rdsd_repr_{name}"] = round(float(np.median(sd["representation"])), 2)
        macros[f"rdsd_regr_{name}"] = round(float(np.median(sd["regressor"])), 2)
        macros[f"rd_regr_minus_repr_{name}"] = round(float(np.median(dd)), 2)
        macros[f"rd_regr_minus_repr_lo_{name}"] = round(float(lo), 2)
        macros[f"rd_regr_minus_repr_hi_{name}"] = round(float(hi), 2)
        macros[f"rd_regr_minus_repr_excl0_{name}"] = bool(lo > 0 or hi < 0)
        macros[f"rd_repr_{name}"] = round(float(np.median(span["representation"])), 2)
        macros[f"rd_regr_{name}"] = round(float(np.median(span["regressor"])), 2)
        print(f"  {name:7s} repr={np.median(span['representation']):6.2f} pp  "
              f"regr={np.median(span['regressor']):6.2f} pp  "
              f"regr-repr span={np.median(dd):+6.2f} [{lo:+.2f},{hi:+.2f}]"
              f"{'*' if (lo > 0 or hi < 0) else ' '}  "
              f"SD={np.median(ds_):+5.2f} [{slo:+.2f},{shi:+.2f}]"
              f"{'*' if (slo > 0 or shi < 0) else ' '}", flush=True)
        del X, Xb, draws
    return pd.DataFrame(rows), macros


def main() -> None:
    sp = _load_mod("22_matched_budget_spans.py")
    strat = _load_mod("11_stratified.py")
    runs = sp.build_outcomes()

    I, m1 = b2_interactions(strat, runs)
    R, m2 = b31_risk_difference(strat, runs)
    I.to_csv(T / "library_factor_interactions.csv", index=False)
    R.to_csv(T / "spans_risk_difference.csv", index=False)

    out = {**{k: v for k, v in m1.items() if v is not None}, **m2}
    (T / "interaction_scale_summary.json").write_text(json.dumps(out, indent=2, sort_keys=True))
    print(f"\nwrote 2 tables + interaction_scale_summary.json ({len(out)} values)")


if __name__ == "__main__":
    main()
