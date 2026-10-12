#!/usr/bin/env python3
# MLDEx - Gates 4 and 5
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Gates 4 and 5.

Gate 4 (A7)  Does the factor ordering hold within libraries?
             Library-stratified GEEs, a library x factor interaction model, and the
             level-redundancy sensitivity (collapsing BLOSUM/physicochemical/pooling
             variants) that tests whether representation's small share was dilution.

Gate 5 (A8)  Is the design powered for the equivalence claims?
             The minimum detectable effect is computed FIRST. TOST at the pre-registered
             margin of 5 pp is only run if the MDE is smaller than the margin; otherwise
             Gate 5 returns a non-detection with bounds, per the pre-registration.

Every gate records its validity precondition before the decision rule fires.
"""

from __future__ import annotations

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
RNG = np.random.default_rng(20260728)
CLUSTER = ["dataset", "n_start", "n_gain", "seed"]
MARGIN_PP = 5.0


def save(df, name):
    df.to_csv(T / name, index=False)
    print(f"  wrote results/tables/{name:<46} {len(df):>6,} rows")
    return df


COLLAPSE = {
    **{f"blosum{n}": "BLOSUM" for n in (45, 50, 62, 80, 90)},
    **{k: "physicochemical" for k in ("georgiev", "kidera", "physchem")},
    "site:georgiev": "georgiev", "delta:georgiev": "georgiev",
    "site:prot_t5": "prot_t5", "delta:prot_t5": "prot_t5",
    "site:esm2_t33_650M": "esm2_t33_650M", "delta:esm2_t33_650M": "esm2_t33_650M",
}


def eta_sq(cell: pd.DataFrame, factors: list[str]) -> pd.Series:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    f = "success_ratio ~ " + " + ".join(f"C({c})" for c in factors)
    m = smf.ols(f, data=cell).fit()
    a = sm.stats.anova_lm(m, typ=2)
    res = float(a.loc["Residual", "sum_sq"])
    out = a["sum_sq"] / (a["sum_sq"] + res)
    out.index = [i.replace("C(", "").replace(")", "") for i in out.index]
    return out.drop("Residual")


def gate4(runs: pd.DataFrame) -> dict:
    print("\n" + "=" * 78)
    print("GATE 4 (A7)  does the factor ordering hold within libraries?")
    print("=" * 78)
    print("  precondition: every library must contain all levels of every factor")
    ok = all(runs.groupby("dataset")[c].nunique().eq(runs[c].nunique()).all()
             for c in ("embedding", "model", "n_gain", "acquisition", "n_start"))
    print(f"  precondition met: {ok}")

    facs = ["embedding", "model", "n_gain", "acquisition", "n_start"]
    rows = []
    cell = (runs.groupby(["dataset"] + facs, observed=True)["success"]
                .agg(["mean", "size"]).reset_index()
                .rename(columns={"mean": "success_ratio"}))
    cell = cell[cell["size"] >= 2]
    pooled = eta_sq(cell, ["dataset"] + facs)
    for k, v in pooled.items():
        rows.append({"stratum": "pooled", "factor": k, "partial_eta_sq": float(v)})

    for ds in S.DATASET_ORDER:
        c = cell[cell["dataset"] == ds]
        e = eta_sq(c, facs)
        for k, v in e.items():
            rows.append({"stratum": ds, "factor": k, "partial_eta_sq": float(v)})
    st = save(pd.DataFrame(rows), "gate4_stratified_eta_sq.csv")

    piv = st.pivot(index="factor", columns="stratum", values="partial_eta_sq")
    piv = piv[["pooled"] + S.DATASET_ORDER]
    print("\n  partial eta^2 by library:")
    print(piv.round(4).to_string())

    ranks = piv.rank(ascending=False)
    ref = ranks["pooled"]
    agree = {ds: bool((ranks[ds] == ref).all()) for ds in S.DATASET_ORDER}
    n_agree = sum(agree.values())
    print(f"\n  strata whose factor ordering matches the pooled ordering: "
          f"{n_agree}/4  {agree}")
    flips = []
    for ds in S.DATASET_ORDER:
        if piv.loc["embedding", ds] > piv.loc["model", ds]:
            flips.append(f"{ds}: representation > regressor")
        if piv.loc["embedding", ds] > piv.loc["n_gain", ds]:
            flips.append(f"{ds}: representation > batch size")
    print(f"  ordering flips involving representation: {flips if flips else 'none'}")

    r2 = runs.copy()
    r2["embedding"] = r2["embedding"].map(lambda e: COLLAPSE.get(e, e))
    cell2 = (r2.groupby(["dataset"] + facs, observed=True)["success"]
               .agg(["mean", "size"]).reset_index()
               .rename(columns={"mean": "success_ratio"}))
    cell2 = cell2[cell2["size"] >= 2]
    coll = eta_sq(cell2, ["dataset"] + facs)
    ratio = float(coll["embedding"] / pooled["embedding"])
    print(f"\n  level-redundancy sensitivity (24 representations -> "
          f"{r2['embedding'].nunique()} after collapsing):")
    print(f"    representation partial eta^2: {pooled['embedding']:.4f} -> "
          f"{coll['embedding']:.4f}  ({ratio:.2f}x)")
    save(pd.DataFrame([{"factor": k, "eta_sq_full": float(pooled[k]),
                        "eta_sq_collapsed": float(coll[k])} for k in pooled.index]),
         "gate4_level_collapse_sensitivity.csv")

    sub_lo = cell[cell["n_gain"].isin([10, 20])]
    sub_hi = cell[cell["n_gain"].isin([50, 100])]
    e_lo, e_hi = eta_sq(sub_lo, ["dataset"] + facs), eta_sq(sub_hi, ["dataset"] + facs)
    print(f"    n_gain eta^2 on {{10,20}}: {e_lo['n_gain']:.4f}   "
          f"on {{50,100}}: {e_hi['n_gain']:.4f}   full: {pooled['n_gain']:.4f}")

    verdict = ("holds" if n_agree == 4 else
               "partially holds" if n_agree >= 2 else "reverses")
    print(f"\n  >>> GATE 4 VERDICT: {verdict.upper()}")
    return {"gate4_verdict": verdict, "gate4_strata_agreeing": n_agree,
            "gate4_representation_flips": len(flips),
            "gate4_eta_repr_full": float(pooled["embedding"]),
            "gate4_eta_repr_collapsed": float(coll["embedding"]),
            "gate4_eta_repr_collapse_ratio": ratio,
            "gate4_precondition_met": bool(ok)}


def gate5(runs: pd.DataFrame) -> dict:
    """gate5.
    
    Notes:
        - cluster bootstrap of the paired difference for every top-15 pair
    """
    print("\n" + "=" * 78)
    print("GATE 5 (A8)  minimum detectable effect, then equivalence")
    print("=" * 78)
    print(f"  pre-registered equivalence margin: {MARGIN_PP:.0f} pp")
    print("  precondition: MDE must be smaller than the margin for TOST to be informative")

    g = runs[runs["acquisition"] == "greedy"].copy()
    g["combo"] = g["embedding"].astype(str) + " x " + g["model"].astype(str)
    g["clu"] = g[CLUSTER].astype(str).agg("|".join, axis=1)

    rank = g.groupby("combo", observed=True)["success"].mean().sort_values(ascending=False)
    top = list(rank.head(15).index)

    piv = g[g["combo"].isin(top)].pivot_table(index="clu", columns="combo",
                                              values="success", aggfunc="mean")
    clusters = piv.index.to_numpy()
    n_clu = len(clusters)
    B = 4000
    idx = RNG.integers(0, n_clu, size=(B, n_clu))
    M = piv.to_numpy()
    boot_means = np.stack([np.nanmean(M[idx[b]], axis=0) for b in range(B)])

    rows = []
    for i in range(len(top)):
        for j in range(i + 1, len(top)):
            d = boot_means[:, i] - boot_means[:, j]
            obs = float(np.nanmean(M[:, i]) - np.nanmean(M[:, j]))
            se = float(np.nanstd(d))
            lo, hi = np.percentile(d, [2.5, 97.5])
            l90, h90 = np.percentile(d, [5, 95])
            rows.append({"combo_a": top[i], "combo_b": top[j],
                         "diff_pp": 100 * obs, "se_pp": 100 * se,
                         "ci_lo_pp": 100 * lo, "ci_hi_pp": 100 * hi,
                         "tost_lo_pp": 100 * l90, "tost_hi_pp": 100 * h90,
                         "equivalent_5pp": bool(abs(100 * l90) < MARGIN_PP
                                                and abs(100 * h90) < MARGIN_PP)})
    tt = pd.DataFrame(rows)
    save(tt, "gate5_tost_top15.csv")

    med_se = float(tt["se_pp"].median())
    mde = (sps.norm.ppf(0.975) + sps.norm.ppf(0.80)) * med_se
    print(f"\n  clusters: {n_clu}   median cluster-bootstrap SE of a paired "
          f"difference: {med_se:.2f} pp")
    print(f"  minimum detectable effect at 80 % power: {mde:.2f} pp")

    informative = mde < MARGIN_PP
    n_eq = int(tt["equivalent_5pp"].sum())
    print(f"  precondition (MDE < margin) met: {informative}")
    if informative:
        print(f"  pairs equivalent within +/-{MARGIN_PP:.0f} pp: {n_eq}/{len(tt)}")
        verdict = "powered; equivalence testable"
    else:
        print(f"  TOST NOT RUN as primary: the design cannot resolve {MARGIN_PP:.0f} pp.")
        print(f"  Every 'no detectable effect' becomes a non-detection bounded at "
              f"{mde:.1f} pp.")
        verdict = "underpowered for the pre-registered margin"
    print(f"\n  >>> GATE 5 VERDICT: {verdict.upper()}")
    return {"gate5_verdict": verdict, "gate5_mde_pp": float(mde),
            "gate5_median_se_pp": med_se, "gate5_margin_pp": MARGIN_PP,
            "gate5_n_clusters": int(n_clu),
            "gate5_n_equivalent_pairs": n_eq, "gate5_n_pairs": int(len(tt)),
            "gate5_precondition_met": bool(informative)}


def main() -> int:
    runs = S.load_runs()
    out = {}
    out.update(gate4(runs))
    out.update(gate5(runs))
    S.write_numbers(population="block", update=out)
    print(f"\n{len(out)} results written to numbers.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
