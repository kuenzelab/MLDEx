#!/usr/bin/env python3
# MLDEx - B.3.3 follow-up: which coefficients the clustering choice moves, and the G = 16
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""B.3.3 follow-up: which coefficients the clustering choice moves, and the G = 16 problem.

Two things the side-by-side SE comparison raised and did not answer.

  1. On PHOT one coefficient's standard error is five times larger under the fine
     clustering than under the coarse one. Whether that matters depends entirely on which
     coefficient it is: a level carrying a reported claim makes the clustering choice
     load-bearing for that claim, a nuisance level does not. It is identified here.

  2. The per-library fits group on (n_start, n_gain), which is 16 groups, not the 48
     scenarios the anticonservatism caveat in Note S1 refers to. At G = 16 a cluster-robust
     sandwich is materially anticonservative and normal quantiles are the wrong reference
     distribution -- the same pair of problems B.4.1 met at G = 12.

     The quantile half is corrected here: intervals are rebuilt with t(15) in place of the
     normal, which widens them by about 9%. The leverage half (CR2/CR3) is NOT applied, and
     the residual bias from omitting it runs in the anticonservative direction, so every
     per-library interval in this paper should be read as no wider than the truth.

No new simulation. Reads results/derived/runs.parquet.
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
RNG = np.random.default_rng(20260802)
N_DRAW = 20000


def _load(name: str):
    p = Path(__file__).resolve().parent / name
    spec = importlib.util.spec_from_file_location("_m_" + name[:2], p)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def which_coefficients(sc, runs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Per-coefficient SE ratio between the two clustering units, every library."""
    import statsmodels.api as sm
    print("\n[1] which coefficients the clustering unit moves")
    d = sc.strat_prep(runs)
    rows = []
    for ds in S.DATASET_ORDER:
        sub = d[d["dataset"] == ds]
        f = "success ~ C(representation) + C(regressor) + C(acq) + C(ngain) + C(nstart)"
        se = {}
        for tag, cols in (("coarse", ["n_start", "n_gain"]),
                          ("fine", ["n_start", "n_gain", "seed"])):
            g = sub[cols].astype(str).agg("|".join, axis=1)
            m = sm.GEE.from_formula(f, groups=g, data=sub, family=sm.families.Binomial(),
                                    cov_struct=sm.cov_struct.Independence()).fit(maxiter=100)
            se[tag] = m.bse
            if tag == "fine":
                params = m.params
        common = [k for k in se["coarse"].index if k in se["fine"].index]
        for k in common:
            rows.append({"dataset": ds, "term": k,
                         "coef": float(params[k]),
                         "se_coarse": float(se["coarse"][k]),
                         "se_fine": float(se["fine"][k]),
                         "ratio": float(se["fine"][k] / se["coarse"][k])})
    R = pd.DataFrame(rows)
    worst = R.loc[R.groupby("dataset")["ratio"].idxmax()]
    for r in worst.itertuples():
        print(f"  {r.dataset:5s} largest ratio {r.ratio:5.2f}x  on  {r.term}  "
              f"(coef {r.coef:+.3f}, SE {r.se_coarse:.3f} -> {r.se_fine:.3f})")
    w = worst[worst["dataset"] == "PHOT"].iloc[0]
    macros = {"clust_worst_term_PHOT": str(w["term"]),
              "clust_worst_ratio_PHOT": round(float(w["ratio"]), 2),
              "clust_worst_coef_PHOT": round(float(w["coef"]), 3),
              "clust_frac_above_two": round(float((R["ratio"] > 2).mean()), 4),
              "clust_n_above_two": int((R["ratio"] > 2).sum()),
              "clust_n_terms": int(len(R))}
    print(f"  {int((R['ratio'] > 2).sum())} of {len(R)} coefficients move by more than 2x")
    return R, macros


def smallG_intervals(strat, runs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The headline per-library contrast, with t(G-1) in place of normal quantiles."""
    print("\n[2] per-library contrast under t(G-1) rather than normal quantiles")
    G = 16
    infl = float(sps.t.ppf(0.975, G - 1) / sps.norm.ppf(0.975))
    print(f"  G = {G} groups per library; t({G-1}) widens a 95% interval by {infl:.3f}x")
    rows, macros = [], {"smallG_groups": G, "smallG_inflation": round(infl, 3)}
    d = runs.copy()
    for ds in S.DATASET_ORDER:
        m = strat.fit_library(d, ds)
        p, se = m.params, m.bse
        store = {}
        for lab, pre in (("representation", "C(representation)"),
                         ("regressor", "C(regressor)")):
            b = np.array([p[i] for i in p.index if i.startswith(pre)])
            s = np.array([se[i] for i in p.index if i.startswith(pre)])
            b = np.concatenate([[0.0], b])
            for scale, tag in ((1.0, "normal"), (infl, "t15")):
                ss = np.concatenate([[0.0], s * scale])
                dr = RNG.normal(b[None, :], ss[None, :], size=(N_DRAW, len(b)))
                w = np.where(ss > 0, 1.0 / np.maximum(ss, 1e-12) ** 2, 0.0)
                mu = (dr * w[None, :]).sum(1) / w.sum()
                tau2 = np.maximum(dr.var(1, ddof=1) - (ss ** 2).mean(), 0.0)
                sh = mu[:, None] + (tau2[:, None] / (tau2[:, None] + ss[None, :] ** 2)) \
                    * (dr - mu[:, None])
                store[(lab, tag)] = sh.std(1, ddof=1)
        for tag in ("normal", "t15"):
            dd = store[("regressor", tag)] - store[("representation", tag)]
            lo, hi = np.percentile(dd, [2.5, 97.5])
            rows.append({"dataset": ds, "quantiles": tag,
                         "regr_minus_repr_sd": float(np.median(dd)),
                         "ci_lo": float(lo), "ci_hi": float(hi),
                         "excludes_zero": bool(lo > 0 or hi < 0)})
        a = rows[-2]
        b_ = rows[-1]
        flag = "" if a["excludes_zero"] == b_["excludes_zero"] else "   VERDICT CHANGES"
        print(f"  {ds:5s} normal {a['regr_minus_repr_sd']:+6.3f} "
              f"[{a['ci_lo']:+.3f},{a['ci_hi']:+.3f}]"
              f"{'*' if a['excludes_zero'] else ' '}   "
              f"t(15) [{b_['ci_lo']:+.3f},{b_['ci_hi']:+.3f}]"
              f"{'*' if b_['excludes_zero'] else ' '}{flag}")
    C = pd.DataFrame(rows)
    macros["smallG_verdict_changes"] = int(
        (C[C["quantiles"] == "normal"]["excludes_zero"].to_numpy()
         != C[C["quantiles"] == "t15"]["excludes_zero"].to_numpy()).sum())
    for r in C[C["quantiles"] == "t15"].itertuples():
        macros[f"smallG_t15_excl0_{r.dataset}"] = bool(r.excludes_zero)
        macros[f"smallG_t15_lo_{r.dataset}"] = round(float(r.ci_lo), 3)
        macros[f"smallG_t15_hi_{r.dataset}"] = round(float(r.ci_hi), 3)
    return C, macros


def main() -> None:
    strat = _load("11_stratified.py")
    sc = _load("25_span_scale_and_clustering.py")
    runs = S.load_runs()
    runs = runs[runs["n_start"] <= S.PRIMARY_NSTART_MAX]
    print(f"small-G diagnostics on {len(runs):,} runs")

    R, m1 = which_coefficients(sc, runs)
    C, m2 = smallG_intervals(strat, runs)
    R.to_csv(T / "clustering_se_by_coefficient.csv", index=False)
    C.to_csv(T / "smallG_interval_sensitivity.csv", index=False)
    out = {**m1, **m2}
    (T / "smallG_summary.json").write_text(json.dumps(out, indent=2, sort_keys=True))
    print(f"\nwrote 2 tables + smallG_summary.json ({len(out)} values)")


if __name__ == "__main__":
    main()
