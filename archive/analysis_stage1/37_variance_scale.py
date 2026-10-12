#!/usr/bin/env python3
# MLDEx - C4. Is the factor ordering an artefact of decomposing variance on the wrong scale?
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""C4. Is the factor ordering an artefact of decomposing variance on the wrong scale?

The partial eta-squared behind Figure 3 is an ordinary-least-squares ANOVA fitted to
cell-level SUCCESS PROPORTIONS. Two assumptions of that fit are false here by construction:

  * homoscedasticity. A proportion's sampling variance is p(1-p)/n, so cells near 0 or 1
    carry far less noise than cells near 0.5. This study's cells span almost the whole
    interval -- PHOT sits near the floor, RASK near the ceiling -- so the residual variance
    the denominator of eta-squared is built from is not one quantity but a systematically
    varying one.
  * equal weight. Cells differ in how many runs they aggregate, and OLS on the proportions
    weights a 12-run cell like a 200-run cell.

Neither is fatal to a RANKING, which is all Figure 3 claims, but that has to be shown rather
than assumed. Three decompositions are computed on the same design:

  ols_raw    what the study currently reports: OLS on the untransformed proportion.
  ft_arcsine OLS on the Freeman-Tukey double-arcsine transform, weighted by cell size. The
             transform is variance-stabilising for a binomial proportion -- the transformed
             value has variance approximately 1/(4n) regardless of p -- so this is the same
             estimator with its assumption repaired.
  deviance   the binomial-GLM analogue: each factor's share of the null deviance it explains
             when entered into a logistic model of the underlying counts. This makes no
             normality assumption at all.

If the three agree on which factor leads in each stratum, the ordering is a property of the
data and Figure 3 stands with a note that the magnitudes are scale-dependent. If they
disagree, the figure carries a claim its estimator cannot support and must be demoted.

No new simulation. Reads results/derived/runs.parquet.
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
FACS = ["embedding", "model", "n_gain", "acquisition", "n_start"]
LABEL = {"embedding": "representation", "model": "regressor", "n_gain": "batch size",
         "acquisition": "acquisition", "n_start": "initial set size"}


def cells(runs: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    c = (runs.groupby(by, observed=True)["success"].agg(["mean", "size", "sum"])
         .reset_index().rename(columns={"mean": "p", "size": "n", "sum": "k"}))
    return c[c["n"] >= 2]


def ols_eta(c: pd.DataFrame, facs: list[str], y: str, w: str | None) -> pd.Series:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    f = f"{y} ~ " + " + ".join(f"C({x})" for x in facs)
    m = (smf.wls(f, data=c, weights=c[w]).fit() if w else smf.ols(f, data=c).fit())
    a = sm.stats.anova_lm(m, typ=2)
    res = float(a.loc["Residual", "sum_sq"])
    out = a["sum_sq"] / (a["sum_sq"] + res)
    out.index = [i.replace("C(", "").replace(")", "") for i in out.index]
    return out.drop("Residual")


def deviance_share(c: pd.DataFrame, facs: list[str]) -> pd.Series:
    """Each factor's share of explained deviance in a binomial GLM of the counts.

    Type-II style: the drop in deviance from removing that factor from the full model,
    normalised by the full model's explained deviance. No normality assumption anywhere.
    """
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    c = c.copy()
    c["fail"] = c["n"] - c["k"]
    full_f = "k + fail ~ " + " + ".join(f"C({x})" for x in facs)
    full = smf.glm(full_f, data=c, family=sm.families.Binomial()).fit()
    null = smf.glm("k + fail ~ 1", data=c, family=sm.families.Binomial()).fit()
    explained = float(null.deviance - full.deviance)
    out = {}
    for x in facs:
        rest = [z for z in facs if z != x]
        sub_f = ("k + fail ~ " + " + ".join(f"C({z})" for z in rest)) if rest \
            else "k + fail ~ 1"
        sub = smf.glm(sub_f, data=c, family=sm.families.Binomial()).fit()
        out[x] = float(sub.deviance - full.deviance) / max(explained, 1e-12)
    return pd.Series(out)


def main() -> None:
    """main.
    
    Notes:
        - Freeman-Tukey double arcsine, variance ~ 1/(4n) independent of p
    """
    runs = S.load_runs()
    runs = runs[runs["n_start"] <= S.PRIMARY_NSTART_MAX]
    print(f"C4 variance-decomposition scale check on {len(runs):,} runs")

    rows = []
    for ds in ["pooled"] + list(S.DATASET_ORDER):
        sub = runs if ds == "pooled" else runs[runs["dataset"] == ds]
        by = (["dataset"] + FACS) if ds == "pooled" else FACS
        facs = by
        c = cells(sub, by)
        c["ft"] = 0.5 * (np.arcsin(np.sqrt(c["k"] / (c["n"] + 1)))
                         + np.arcsin(np.sqrt((c["k"] + 1) / (c["n"] + 1))))
        e_raw = ols_eta(c, facs, "p", None)
        e_ft = ols_eta(c, facs, "ft", "n")
        e_dev = deviance_share(c, facs)
        for f in FACS:
            rows.append({"stratum": ds, "factor": LABEL[f],
                         "ols_raw": float(e_raw.get(f, np.nan)),
                         "ft_arcsine": float(e_ft.get(f, np.nan)),
                         "deviance": float(e_dev.get(f, np.nan))})
        print(f"  fitted {ds}", flush=True)

    D = pd.DataFrame(rows)
    print("\n  leading factor per stratum, by decomposition:")
    agree, lead = [], []
    for ds, g in D.groupby("stratum", sort=False):
        winners = {m: g.loc[g[m].idxmax(), "factor"] for m in
                   ("ols_raw", "ft_arcsine", "deviance")}
        ok = len(set(winners.values())) == 1
        agree.append(ok)
        lead.append({"stratum": ds, **winners, "agree": ok})
        print(f"    {ds:7s} raw={winners['ols_raw']:16s} ft={winners['ft_arcsine']:16s} "
              f"dev={winners['deviance']:16s} {'AGREE' if ok else '<< DISAGREE'}")

    print("\n  rank agreement across all five factors (Spearman):")
    rho = {}
    for m in ("ft_arcsine", "deviance"):
        vals = []
        for ds, g in D.groupby("stratum", sort=False):
            vals.append(g["ols_raw"].rank().corr(g[m].rank(), method="spearman"))
        rho[m] = float(np.nanmean(vals))
        print(f"    ols_raw vs {m:12s} mean rho = {rho[m]:+.3f}")

    L = pd.DataFrame(lead)
    D.to_csv(T / "variance_scale_decompositions.csv", index=False)
    L.to_csv(T / "variance_scale_leaders.csv", index=False)
    out = {"all_strata_agree_on_leader": bool(all(agree)),
           "n_strata": int(len(agree)), "n_agreeing": int(sum(agree)),
           "mean_rho_ft": round(rho["ft_arcsine"], 3),
           "mean_rho_deviance": round(rho["deviance"], 3)}
    (T / "variance_scale_summary.json").write_text(json.dumps(out, indent=2, sort_keys=True))
    print(f"\n  verdict: leader agrees in {sum(agree)}/{len(agree)} strata")
    print(f"\nwrote 2 tables + variance_scale_summary.json")


if __name__ == "__main__":
    main()
