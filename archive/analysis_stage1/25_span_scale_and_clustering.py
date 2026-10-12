#!/usr/bin/env python3
# MLDEx - B.3.2 the span's level-count asymmetry, and B.3.3 the choice of clustering unit
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""B.3.2 the span's level-count asymmetry, and B.3.3 the choice of clustering unit.

B.3.2. A span is max minus min over a factor's levels, and the expected range of a sample
    grows with the sample size even when the per-level dispersion is identical. The three
    quantities compared in Table 1 have 24, 9 and 4 levels, so the statistic is biased in
    favour of the factor with the most of them. Shrinkage corrects the individual
    coefficients but not this: it pulls every level toward the block mean without changing
    how many order statistics the range is taken over.

    The scale-free alternative is the between-level standard deviation itself. The
    empirical-Bayes estimator already computes it as a method-of-moments variance
    component, tau^2 = max(var(b) - mean(se^2), 0), which is defined identically whatever
    the level count. Both are reported from the same coefficient draws, so the only
    difference between them is the functional.

    This is a validity check rather than a robustness note. The claim that survives from
    the stratification conclusion --- regressor above representation pooled and on YAP1,
    below it on RASK --- is a 9-level span against a 24-level span, and RASK is precisely
    the stratum where the bias runs in the direction of the reported result. If the
    correction moves that contrast, the conclusion moves with it.

B.3.3. Two clustering units are in play. The GEE groups on (library, n_start, n_gain),
    giving 64 pooled and 16 per library; every bootstrap interval in the paper resamples
    the finer (library, n_start, n_gain, seed) scenario, giving 192 and 48. Sixteen groups
    is small enough that the sandwich estimator is materially anticonservative, and the
    paper flags this for the 48-scenario fits but not for the 16-group ones it actually
    uses. Both are fitted here and their standard errors reported side by side.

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

warnings.filterwarnings("ignore")
T = S.TABLES
RNG = np.random.default_rng(20260801)
N_DRAW = 20000
BLOCKS = {"representation": "C(representation)", "regressor": "C(regressor)",
          "batch 10->100": "C(ngain)"}


def _load(name: str):
    p = Path(__file__).resolve().parent / name
    spec = importlib.util.spec_from_file_location("_m_" + name[:2], p)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def _draws(b: np.ndarray, se: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shrunken draws, and the two functionals of them.

    The reference level is carried explicitly at zero with zero standard error: a span or a
    dispersion over a factor's levels is over ALL its levels, not over the contrasts.
    
    Notes:
        - scale-free in the level count
    """
    b = np.concatenate([[0.0], b])
    se = np.concatenate([[0.0], se])
    d = RNG.normal(b[None, :], se[None, :], size=(N_DRAW, len(b)))
    w = np.where(se > 0, 1.0 / np.maximum(se, 1e-12) ** 2, 0.0)
    mu = (d * w[None, :]).sum(1) / w.sum()
    tau2 = np.maximum(d.var(1, ddof=1) - (se ** 2).mean(), 0.0)
    sh = mu[:, None] + (tau2[:, None] / (tau2[:, None] + se[None, :] ** 2)) \
        * (d - mu[:, None])
    rng_ = sh.max(1) - sh.min(1)
    sd_ = sh.std(1, ddof=1)
    return rng_, sd_


def b32_level_count(strat, runs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """b32_level_count.
    
    Notes:
        - the batch quantity is a single contrast, not a block dispersion; it is
    """
    print("\n[B.3.2] span vs between-level SD (level-count asymmetry)")
    rows, macros = [], {}
    d = runs.copy()
    for ds in [None] + S.DATASET_ORDER:
        name = "pooled" if ds is None else ds
        m = strat.fit_library(d, ds)
        p, se = m.params, m.bse
        store = {}
        for lab, pre in BLOCKS.items():
            bb = np.array([p[i] for i in p.index if i.startswith(pre)])
            ss = np.array([se[i] for i in p.index if i.startswith(pre)])
            if lab == "batch 10->100":
                rng_ = np.abs(RNG.normal(float(bb[-1]), float(ss[-1]), N_DRAW))
                sd_ = rng_ / np.sqrt(2.0)
                n_lev = 2
            else:
                rng_, sd_ = _draws(bb, ss)
                n_lev = len(bb) + 1
            store[lab] = (rng_, sd_)
            rows.append({"stratum": name, "quantity": lab, "n_levels": n_lev,
                         "span": float(np.median(rng_)),
                         "span_lo": float(np.percentile(rng_, 2.5)),
                         "span_hi": float(np.percentile(rng_, 97.5)),
                         "between_level_sd": float(np.median(sd_)),
                         "sd_lo": float(np.percentile(sd_, 2.5)),
                         "sd_hi": float(np.percentile(sd_, 97.5))})
        for lab, a, bq in (("regressor - representation", "regressor", "representation"),):
            for func, tag in ((0, "span"), (1, "sd")):
                dd = store[a][func] - store[bq][func]
                lo, hi = np.percentile(dd, [2.5, 97.5])
                rows.append({"stratum": name, "quantity": f"{lab} ({tag})",
                             "n_levels": np.nan, "span": float(np.median(dd)),
                             "span_lo": float(lo), "span_hi": float(hi),
                             "between_level_sd": np.nan, "sd_lo": np.nan, "sd_hi": np.nan})
                macros[f"b32_{tag}_regr_minus_repr_{name}"] = round(float(np.median(dd)), 3)
                macros[f"b32_{tag}_lo_{name}"] = round(float(lo), 3)
                macros[f"b32_{tag}_hi_{name}"] = round(float(hi), 3)
                macros[f"b32_{tag}_excl0_{name}"] = bool(lo > 0 or hi < 0)
        r_ = [x for x in rows if x["stratum"] == name]
        sp = {x["quantity"]: x for x in r_}
        print(f"  {name:7s} repr: span={sp['representation']['span']:5.2f} "
              f"SD={sp['representation']['between_level_sd']:5.2f} (24 levels)   "
              f"regr: span={sp['regressor']['span']:5.2f} "
              f"SD={sp['regressor']['between_level_sd']:5.2f} (9 levels)   "
              f"regr-repr: span={macros[f'b32_span_regr_minus_repr_{name}']:+6.3f}"
              f"{'*' if macros[f'b32_span_excl0_{name}'] else ' '}  "
              f"SD={macros[f'b32_sd_regr_minus_repr_{name}']:+6.3f}"
              f"{'*' if macros[f'b32_sd_excl0_{name}'] else ' '}", flush=True)
    return pd.DataFrame(rows), macros


def b33_clustering(strat, runs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The same model under the coarse and the fine clustering unit."""
    import statsmodels.api as sm
    print("\n[B.3.3] standard errors under both clustering units")
    rows, macros = [], {}
    d = strat_prep(runs)
    for ds in [None] + S.DATASET_ORDER:
        name = "pooled" if ds is None else ds
        sub = d if ds is None else d[d["dataset"] == ds]
        f = ("success ~ C(representation) + C(regressor) + C(acq) + C(ngain) + C(nstart)"
             + ("" if ds is not None else " + C(dataset)"))
        out = {}
        for tag, cols in (("coarse (GEE group)", ["dataset", "n_start", "n_gain"]),
                          ("fine (scenario)", ["dataset", "n_start", "n_gain", "seed"])):
            g = sub[cols].astype(str).agg("|".join, axis=1)
            m = sm.GEE.from_formula(f, groups=g, data=sub,
                                    family=sm.families.Binomial(),
                                    cov_struct=sm.cov_struct.Independence()).fit(maxiter=100)
            out[tag] = (m.bse, int(g.nunique()))
        a, b = out["coarse (GEE group)"], out["fine (scenario)"]
        common = [k for k in a[0].index if k in b[0].index]
        ratio = (b[0][common] / a[0][common]).replace([np.inf, -np.inf], np.nan).dropna()
        rows.append({"stratum": name, "n_groups_coarse": a[1], "n_groups_fine": b[1],
                     "median_se_ratio_fine_over_coarse": float(ratio.median()),
                     "min_ratio": float(ratio.min()), "max_ratio": float(ratio.max())})
        print(f"  {name:7s} groups {a[1]:3d} -> {b[1]:3d}   "
              f"median SE ratio (fine/coarse) = {ratio.median():.3f}  "
              f"[{ratio.min():.3f}, {ratio.max():.3f}]", flush=True)
    C = pd.DataFrame(rows)
    macros["b33_ratio_median_pooled"] = round(
        float(C[C["stratum"] == "pooled"]["median_se_ratio_fine_over_coarse"].iloc[0]), 3)
    macros["b33_ratio_min"] = round(float(C["median_se_ratio_fine_over_coarse"].min()), 3)
    macros["b33_ratio_max"] = round(float(C["median_se_ratio_fine_over_coarse"].max()), 3)
    macros["b33_groups_coarse_lib"] = int(
        C[C["stratum"] != "pooled"]["n_groups_coarse"].iloc[0])
    macros["b33_groups_fine_lib"] = int(C[C["stratum"] != "pooled"]["n_groups_fine"].iloc[0])
    return C, macros


def strat_prep(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["representation"] = pd.Categorical(
        d["embedding"], categories=["one_hot"] + [e for e in S.EMBEDDINGS if e != "one_hot"])
    d["regressor"] = pd.Categorical(
        d["model"], categories=["linear"] + [m for m in S.MODELS if m != "linear"])
    d["acq"] = pd.Categorical(d["acquisition"], categories=["greedy", "ei", "random"])
    d["ngain"] = pd.Categorical(d["n_gain"], categories=S.N_GAIN)
    d["nstart"] = pd.Categorical(d["n_start"], categories=S.N_START_PRIMARY)
    return d


def main() -> None:
    strat = _load("11_stratified.py")
    runs = S.load_runs()
    runs = runs[runs["n_start"] <= S.PRIMARY_NSTART_MAX]
    print(f"B.3.2 / B.3.3 on {len(runs):,} runs")

    A, m1 = b32_level_count(strat, runs)
    C, m2 = b33_clustering(strat, runs)
    A.to_csv(T / "span_vs_between_level_sd.csv", index=False)
    C.to_csv(T / "clustering_unit_comparison.csv", index=False)
    out = {**m1, **m2}
    (T / "span_scale_summary.json").write_text(json.dumps(out, indent=2, sort_keys=True))
    print(f"\nwrote 2 tables + span_scale_summary.json ({len(out)} values)")


if __name__ == "__main__":
    main()
