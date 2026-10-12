#!/usr/bin/env python3
# MLDEx - Stage 2 - inferential statistics (brief section 4)
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Stage 2 - inferential statistics (brief section 4).

  1. cluster bootstrap over dataset x nStart x nGain x seed scenarios
  2. mixed-effects logistic regression of success (the Figure 2 model) + GEE sensitivity
  3. variance decomposition: partial eta^2 and random-forest permutation importance
  4. exact McNemar over matched scenarios, Holm-corrected, with Cohen's h
  5. pooling-strategy contrast: global mean vs site: vs delta:
  6. robustness: seed spread, leave-one-dataset-out re-ranking, Kendall's W
  7. cost: success per CPU-hour and the cost-adjusted Pareto front

All outputs land in results/tables/. Nothing here prints a number that is not saved.

Notes:
    - fixed: the bootstrap must be reproducible
    - 1. scenario-cluster bootstrap
    - 3. variance decomposition
    - 4. paired McNemar over matched scenarios
    - Any base representation that has BOTH a site: and a delta: variant in the
      registry. This
    - was a hardcoded list of three, which silently dropped SLAE -- the representation
      on which
    - the pooling contrast is largest -- when it was added to the design.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

T = S.TABLES
RNG = np.random.default_rng(20260728)
N_BOOT = 2000
CLUSTER = ["dataset", "n_start", "n_gain", "seed"]
SCENARIO = ["dataset", "n_start", "n_gain", "seed", "acquisition"]


def _holm(p: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = p.argsort()
    adj = np.empty(m)
    running = 0.0
    for rank, k in enumerate(order):
        running = max(running, (m - rank) * p[k])
        adj[k] = min(1.0, running)
    return adj


def save(df: pd.DataFrame, name: str, si: bool = False) -> pd.DataFrame:
    df.to_csv(T / name, index=False)
    if si:
        df.to_csv(S.TAB_SI / name, index=False)
    print(f"  wrote results/tables/{name:<54} {len(df):>7,} rows")
    return df


def cluster_bootstrap(df: pd.DataFrame, entity: list[str], population: str,
                      n_boot: int = N_BOOT) -> pd.DataFrame:
    """Percentile CI for a success ratio, resampling whole scenario clusters.

    Runs sharing a scenario are not independent: they see the same library, the same
    starting set size and the same batch size. Resampling clusters rather than runs
    keeps that dependence in the interval.
    """
    d = df.copy()
    d["_cluster"] = d[CLUSTER].astype(str).agg("|".join, axis=1)
    d["_entity"] = d[entity].astype(str).agg(" x ".join, axis=1)

    succ = d.pivot_table(index="_cluster", columns="_entity", values="success",
                         aggfunc="sum", fill_value=0)
    cnt = d.pivot_table(index="_cluster", columns="_entity", values="success",
                        aggfunc="size", fill_value=0)
    Sm, Nm = succ.to_numpy(float), cnt.to_numpy(float)
    n_clu = Sm.shape[0]

    idx = RNG.integers(0, n_clu, size=(n_boot, n_clu))
    boot = np.empty((n_boot, Sm.shape[1]))
    for b in range(n_boot):
        take = idx[b]
        num, den = Sm[take].sum(0), Nm[take].sum(0)
        boot[b] = np.where(den > 0, num / den, np.nan)

    point = np.where(Nm.sum(0) > 0, Sm.sum(0) / Nm.sum(0), np.nan)
    lo = np.nanpercentile(boot, 2.5, axis=0)
    hi = np.nanpercentile(boot, 97.5, axis=0)
    out = pd.DataFrame({
        "entity": succ.columns, "n_runs": Nm.sum(0).astype(int),
        "n_success": Sm.sum(0).astype(int), "success_ratio": point,
        "boot_lo": lo, "boot_hi": hi,
        "boot_se": np.nanstd(boot, axis=0),
        "n_clusters": n_clu, "n_boot": n_boot, "population": population,
    })
    ent = out["entity"].str.split(" x ", expand=True)
    for i, c in enumerate(entity):
        out.insert(i, c, ent[i])
    wl, wh = S.wilson_ci(out["n_success"], out["n_runs"])
    out["wilson_lo"], out["wilson_hi"] = wl, wh
    return out.drop(columns="entity")


def run_bootstrap(runs: pd.DataFrame) -> None:
    print("\n[1] scenario-cluster bootstrap (%d replicates)" % N_BOOT)
    t0 = time.time()
    greedy = runs[runs["acquisition"] == "greedy"]
    save(cluster_bootstrap(runs, ["acquisition"], "all"), "boot_by_acquisition.csv")
    save(cluster_bootstrap(runs, ["dataset", "acquisition"], "all"),
         "boot_by_dataset_acquisition.csv")
    save(cluster_bootstrap(greedy, ["embedding"], "greedy"), "boot_by_embedding.csv")
    save(cluster_bootstrap(greedy, ["model"], "greedy"), "boot_by_model.csv")
    save(cluster_bootstrap(greedy, ["embedding", "model"], "greedy"),
         "boot_by_combination.csv")
    save(cluster_bootstrap(runs, ["dataset", "acquisition", "n_gain"], "all"),
         "boot_dataset_acquisition_ngain.csv", si=True)
    print(f"  bootstrap took {time.time() - t0:.0f} s")


def build_design(runs: pd.DataFrame) -> pd.DataFrame:
    """build_design.
    
    Notes:
        - references chosen to be the plain baseline a reader would otherwise assume
    """
    d = runs.copy()
    d["scenario"] = d[["dataset", "n_start", "n_gain"]].astype(str).agg("|".join, axis=1)
    d["log2_n_gain"] = np.log2(d["n_gain"])
    d["log2_n_start"] = np.log2(d["n_start"])
    d["representation"] = pd.Categorical(d["embedding"], categories=(
        ["one_hot"] + [e for e in S.EMBEDDINGS if e != "one_hot"]))
    d["regressor"] = pd.Categorical(d["model"], categories=(
        ["linear"] + [m for m in S.MODELS if m != "linear"]))
    d["acq"] = pd.Categorical(d["acquisition"], categories=["greedy", "ei", "random"])
    d["ngain"] = pd.Categorical(d["n_gain"], categories=S.N_GAIN)
    d["nstart"] = pd.Categorical(d["n_start"], categories=S.N_START_PRIMARY)
    d["library"] = pd.Categorical(d["dataset"], categories=["GFP", "YAP1", "RASK", "PHOT"])
    return d


FORMULA_CAT = ("success ~ C(representation) + C(regressor) + C(acq) "
               "+ C(ngain) + C(nstart) + C(library)")
FORMULA_LIN = ("success ~ C(representation) + C(regressor) + C(acq) "
               "+ log2_n_gain + log2_n_start + C(library)")

FAMILY_OF_TERM = {
    "C(acq)": "acquisition policy", "C(ngain)": "batch size (nGain)",
    "C(nstart)": "initial set (nStart)", "C(library)": "library",
    "C(representation)": "representation", "C(regressor)": "regressor",
    "log2_n_gain": "batch size (nGain)", "log2_n_start": "initial set (nStart)",
}


def _tidy(names, params, se, model: str, formula: str, note: str) -> pd.DataFrame:
    rows = []
    z = sps.norm.ppf(0.975)
    for nm, b, s in zip(names, params, se):
        fam = next((v for k, v in FAMILY_OF_TERM.items() if nm.startswith(k)), "intercept")
        lvl = nm.split("[T.")[-1].rstrip("]") if "[T." in nm else nm
        rows.append({
            "term": nm, "family": fam, "level": lvl,
            "log_odds": b, "se": s, "ci_lo": b - z * s, "ci_hi": b + z * s,
            "odds_ratio": np.exp(b), "or_lo": np.exp(b - z * s), "or_hi": np.exp(b + z * s),
            "z": b / s if s else np.nan,
            "p_value": 2 * (1 - sps.norm.cdf(abs(b / s))) if s else np.nan,
            "model": model, "formula": formula, "note": note,
        })
    return pd.DataFrame(rows)


def fit_glmm(runs: pd.DataFrame) -> None:
    """fit_glmm.
    
    Notes:
        - the default BFGS iteration cap is not enough for a design this wide; at
        - maxiter=5000 the variational fit converges and the coefficients are stable
        - GEE sensitivity fit with cluster-robust (sandwich) SEs.
        - An exchangeable working correlation is NOT usable here: with only ~70 clusters
        - returns NaN. An independence working correlation with the same cluster-robust
        - sandwich gives stable estimates that match a cluster-robust logit to 3
          decimals.
        - compact linear-in-log2 summary of the two budget levers, balanced block only
        - Which fit does the paper report? The variational GLMM is not reliably
          convergent on
        - this design (it converges in some runs and not others, with identical data),
          so the
        - brief's documented fallback applies: the reported model is the GEE with
          independence
        - working correlation and cluster-robust sandwich SEs. Its point estimates track
          the
        - GLMM closely; its intervals are the wider, conservative ones. See DECISIONS.md
          D8.
    """
    print("\n[2] mixed-effects logistic regression")
    import statsmodels.api as sm
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    d = build_design(runs)
    results = []

    for tag, sub, note in (
        ("primary", d,
         "balanced block: all four libraries present at every nStart level"),
    ):
        t0 = time.time()
        try:
            m = BinomialBayesMixedGLM.from_formula(
                FORMULA_CAT, {"scenario": "0 + C(scenario)"}, sub)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                r = m.fit_vb(verbose=False, minim_opts={"maxiter": 5000})
                vb_converged = not any("did not converge" in str(x.message) for x in caught)
            if not vb_converged:
                print(f"  !! VB did not converge for {tag}; GEE is the reported model")
            k = len(r.fe_mean)
            tidy = _tidy(r.model.exog_names[:k], r.fe_mean, r.fe_sd,
                         f"BinomialBayesMixedGLM ({tag})", FORMULA_CAT, note)
            tidy["random_effect_sd"] = float(np.exp(r.vcp_mean[0])) if len(r.vcp_mean) else np.nan
            tidy["n_obs"] = len(sub)
            tidy["n_scenarios"] = sub["scenario"].nunique()
            tidy["converged"] = vb_converged
            results.append(tidy)
            print(f"  {tag:<24} GLMM converged={vb_converged}, {len(sub):,} obs, "
                  f"{sub['scenario'].nunique()} scenarios, {time.time() - t0:.0f} s")
        except Exception as e:  # pragma: no cover - reported, not swallowed
            print(f"  !! GLMM failed for {tag}: {type(e).__name__}: {e}")

        t0 = time.time()
        gee = sm.GEE.from_formula(FORMULA_CAT, groups=sub["scenario"], data=sub,
                                  family=sm.families.Binomial(),
                                  cov_struct=sm.cov_struct.Independence())
        gr = gee.fit(maxiter=100)
        assert not np.isnan(gr.params.to_numpy()).any(), "GEE returned NaN coefficients"
        tidy = _tidy(gr.params.index, gr.params.to_numpy(), gr.bse.to_numpy(),
                     f"GEE independence, cluster-robust ({tag})", FORMULA_CAT,
                     note + "; sandwich SEs clustered on scenario")
        tidy["n_obs"] = len(sub)
        tidy["n_scenarios"] = sub["scenario"].nunique()
        tidy["converged"] = bool(gr.converged) if hasattr(gr, "converged") else True
        results.append(tidy)
        print(f"  {tag:<24} GEE  ok, {time.time() - t0:.0f} s")

    bal = d
    gee = sm.GEE.from_formula(FORMULA_LIN, groups=bal["scenario"], data=bal,
                              family=sm.families.Binomial(),
                              cov_struct=sm.cov_struct.Independence())
    gr = gee.fit(maxiter=100)
    results.append(_tidy(gr.params.index, gr.params.to_numpy(), gr.bse.to_numpy(),
                         "GEE independence, log2 slopes",
                         FORMULA_LIN, "per doubling of the budget lever"))

    out = pd.concat(results, ignore_index=True)
    save(out, "glmm_coefficients.csv", si=True)

    headline = out[out["model"].str.startswith("GEE independence, cluster-robust (primary")]
    save(headline, "headline_model_coefficients.csv")

    glmm = out[out["model"].str.startswith("BinomialBayesMixedGLM (primary")]
    if len(glmm) and len(headline):
        cmp = (glmm.set_index("term")[["log_odds", "se"]]
               .join(headline.set_index("term")[["log_odds", "se"]],
                     lsuffix="_glmm", rsuffix="_gee", how="inner").reset_index())
        cmp["abs_diff_log_odds"] = (cmp["log_odds_glmm"] - cmp["log_odds_gee"]).abs()
        cmp["se_ratio_glmm_over_gee"] = cmp["se_glmm"] / cmp["se_gee"]
        save(cmp, "headline_model_glmm_vs_gee.csv", si=True)
        r = float(cmp["log_odds_glmm"].corr(cmp["log_odds_gee"]))
        print(f"  GLMM vs GEE: point-estimate correlation r={r:.4f}, "
              f"max |diff|={cmp['abs_diff_log_odds'].max():.3f} log-odds, "
              f"median SE ratio={cmp['se_ratio_glmm_over_gee'].median():.2f}")
        S.write_numbers(population="block", update={
            "headline_glmm_gee_point_corr": r,
            "headline_glmm_gee_max_abs_diff": float(cmp["abs_diff_log_odds"].max()),
            "headline_glmm_gee_median_se_ratio":
                float(cmp["se_ratio_glmm_over_gee"].median()),
        })


def variance_decomposition(runs: pd.DataFrame) -> None:
    """variance_decomposition.
    
    Notes:
        - cell-level success ratios: one row per fully-crossed design cell, averaged
          over seeds
    """
    print("\n[3] variance decomposition")
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.inspection import permutation_importance

    cell = (runs.groupby(["dataset", "embedding", "model", "n_start", "n_gain",
                          "acquisition"], observed=True)["success"]
                .agg(["mean", "size"]).reset_index()
                .rename(columns={"mean": "success_ratio", "size": "n_runs"}))
    cell = cell[cell["n_runs"] >= 2]

    mod = smf.ols("success_ratio ~ C(dataset) + C(embedding) + C(model) "
                  "+ C(n_start) + C(n_gain) + C(acquisition)", data=cell).fit()
    aov = sm.stats.anova_lm(mod, typ=2)
    aov = aov.rename(columns={"sum_sq": "sum_sq", "df": "df", "F": "F", "PR(>F)": "p_value"})
    ss_resid = float(aov.loc["Residual", "sum_sq"])
    aov["partial_eta_sq"] = aov["sum_sq"] / (aov["sum_sq"] + ss_resid)
    aov["eta_sq"] = aov["sum_sq"] / aov["sum_sq"].sum()
    aov = aov.reset_index().rename(columns={"index": "term"})
    aov["term"] = aov["term"].str.replace(r"C\((.*)\)", r"\1", regex=True)
    aov["r_squared_model"] = mod.rsquared
    aov["n_cells"] = len(cell)
    save(aov, "variance_decomposition_anova.csv")

    X = pd.get_dummies(cell[["dataset", "embedding", "model", "n_start",
                             "n_gain", "acquisition"]].astype(str), drop_first=False)
    y = cell["success_ratio"].to_numpy()
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5,
                               random_state=0, n_jobs=-1).fit(X, y)
    perm = permutation_importance(rf, X, y, n_repeats=10, random_state=0, n_jobs=-1)
    imp = pd.DataFrame({"dummy": X.columns, "importance": perm.importances_mean,
                        "importance_sd": perm.importances_std})
    src = {c: f for f in ["dataset", "embedding", "model", "n_start", "n_gain", "acquisition"]
           for c in X.columns if c.startswith(f + "_")}
    imp["factor"] = imp["dummy"].map(src)
    grouped = (imp.groupby("factor")["importance"].sum().rename("importance_sum")
                 .reset_index().sort_values("importance_sum", ascending=False))
    grouped["importance_share"] = grouped["importance_sum"] / grouped["importance_sum"].sum()
    grouped["rf_oob_r2"] = rf.score(X, y)
    grouped["n_cells"] = len(cell)
    save(grouped, "variance_decomposition_rf_permutation.csv")
    save(imp.sort_values("importance", ascending=False),
         "variance_decomposition_rf_permutation_dummies.csv", si=True)


def mcnemar_matrix(runs: pd.DataFrame) -> None:
    """mcnemar_matrix.
    
    Notes:
        - n matched scenarios
        - Top-15 combinations by success ratio: the sub-matrix reported in the main
          text.
        - Holm is applied WITHIN this family of 105 tests, which is the family the claim
          is
        - about. Correcting these p-values against all 23,220 pairs would be answering a
    """
    print("\n[4] paired McNemar over matched scenarios")
    greedy = runs[runs["acquisition"] == "greedy"].copy()
    greedy["combo"] = greedy["embedding"].astype(str) + " x " + greedy["model"].astype(str)
    greedy["scen"] = greedy[["dataset", "n_start", "n_gain", "seed"]].astype(str).agg(
        "|".join, axis=1)
    piv = greedy.pivot_table(index="scen", columns="combo", values="success", aggfunc="first")
    M = piv.to_numpy(float)
    valid = ~np.isnan(M)
    Mf = np.nan_to_num(M)
    combos = list(piv.columns)

    both = valid.astype(float).T @ valid.astype(float)
    b = (Mf * valid).T @ ((1 - Mf) * valid)
    c = b.T

    rows = []
    n = len(combos)
    for i in range(n):
        for j in range(i + 1, n):
            nb, nc, npair = b[i, j], c[i, j], both[i, j]
            if npair < 10:
                continue
            tot = nb + nc
            p = sps.binomtest(int(nb), int(tot), 0.5).pvalue if tot > 0 else 1.0
            pi = float(np.nansum(M[:, i][valid[:, i] & valid[:, j]]) / npair)
            pj = float(np.nansum(M[:, j][valid[:, i] & valid[:, j]]) / npair)
            rows.append({"combo_a": combos[i], "combo_b": combos[j],
                         "n_matched_scenarios": int(npair),
                         "success_a": pi, "success_b": pj, "diff_pp": 100 * (pi - pj),
                         "b_a_wins": int(nb), "c_b_wins": int(nc),
                         "p_value": p, "cohens_h": float(S.cohens_h(pi, pj))})
    tab = pd.DataFrame(rows)
    tab["p_holm_allpairs"] = _holm(tab["p_value"].to_numpy())
    tab["significant_allpairs_0.05"] = tab["p_holm_allpairs"] < 0.05
    save(tab.sort_values("p_holm_allpairs"), "mcnemar_all_pairs_greedy.csv", si=True)

    rank = (greedy.groupby("combo", observed=True)["success"].mean()
                  .sort_values(ascending=False))
    top = set(rank.head(15).index)
    sub = tab[tab["combo_a"].isin(top) & tab["combo_b"].isin(top)].copy()
    sub["p_holm"] = _holm(sub["p_value"].to_numpy())
    sub["significant_holm_0.05"] = sub["p_holm"] < 0.05
    save(sub.sort_values("p_holm"), "mcnemar_top15_greedy.csv")
    n_sig = int(sub["significant_holm_0.05"].sum())
    n_sig_all = int(sub["significant_allpairs_0.05"].sum())
    print(f"  top-15: {n_sig}/{len(sub)} significant (Holm within the 105-test family), "
          f"{n_sig_all}/{len(sub)} under the all-pairs correction")
    print(f"  all pairs: {int(tab['significant_allpairs_0.05'].sum()):,}/{len(tab):,}")
    S.write_numbers(population="block", update={
        "mcnemar_top15_n_pairs": int(len(sub)),
        "mcnemar_top15_n_significant": n_sig,
        "mcnemar_top15_frac_significant": n_sig / max(len(sub), 1),
        "mcnemar_top15_median_abs_diff_pp": float(sub["diff_pp"].abs().median()),
        "mcnemar_top15_max_abs_h": float(sub["cohens_h"].abs().max()),
        "mcnemar_top15_n_significant_allpairs_correction": n_sig_all,
        "mcnemar_all_n_pairs": int(len(tab)),
        "mcnemar_all_n_significant": int(tab["significant_allpairs_0.05"].sum()),
    })


POOL_FAMILIES = {b: b for b in S.EMBEDDINGS
                 if f"site:{b}" in S.EMBEDDINGS and f"delta:{b}" in S.EMBEDDINGS}


_POOL_BOOT_RNG = np.random.default_rng(20260805)
_POOL_N_BOOT = 4000


def _scenario_boot_ci(s: pd.Series, n_boot: int = _POOL_N_BOOT):
    """95% cluster bootstrap over scenarios for a per-run success series.

    `s` is indexed by "dataset|n_start|n_gain|seed|model"; the scenario is the first four
    fields. Whole scenarios are resampled with replacement and the runs inside each are
    averaged, so the interval prices the correlation between regressors sharing a starting
    set instead of assuming it away.
    """
    key = pd.Series(["|".join(k.split("|")[:4]) for k in s.index], index=s.index)
    per = s.groupby(key).mean()
    v = per.to_numpy(float)
    if len(v) < 2:
        return float("nan"), float("nan")
    draws = v[_POOL_BOOT_RNG.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return np.percentile(draws, 2.5), np.percentile(draws, 97.5)


def pooling_contrast(runs: pd.DataFrame) -> None:
    """Global mean pooling vs site-restricted vs delta features, per family per library.
    
    Notes:
        - The Wilson interval treats these as independent Bernoulli draws. They are
        - not: `scen` here is (dataset, n_start, n_gain, seed, model), so the runs
        - behind one point are nine regressors within each of 48 scenarios and are
        - clustered. A cluster bootstrap over the scenario -- resampling whole
        - (n_start, n_gain, seed) cells and averaging the regressors inside each --
        - prices that correlation. Both are carried; the figure plots the bootstrap.
    """
    print("\n[5] pooling-strategy contrast")
    greedy = runs[runs["acquisition"] == "greedy"].copy()
    greedy["scen"] = greedy[["dataset", "n_start", "n_gain", "seed", "model"]].astype(
        str).agg("|".join, axis=1)

    rows, paired = [], []
    for base in POOL_FAMILIES:
        variants = {"global": base, "site": f"site:{base}", "delta": f"delta:{base}"}
        for ds in S.DATASETS:
            d = greedy[greedy["dataset"] == ds]
            piv = d[d["embedding"].isin(variants.values())].pivot_table(
                index="scen", columns="embedding", values="success", aggfunc="first")
            for name, emb in variants.items():
                if emb not in piv:
                    continue
                s = piv[emb].dropna()
                lo, hi = S.wilson_ci(s.sum(), len(s))
                blo, bhi = _scenario_boot_ci(s)
                rows.append({"family": base, "pooling": name, "embedding": emb,
                             "dataset": ds, "n_runs": int(len(s)),
                             "n_success": int(s.sum()), "success_ratio": float(s.mean()),
                             "wilson_lo": float(lo), "wilson_hi": float(hi),
                             "boot_lo": float(blo), "boot_hi": float(bhi),
                             "n_clusters": int(pd.Series(
                                 ["|".join(k.split("|")[:4]) for k in s.index]).nunique()),
                             "population": "greedy"})
            for name in ("site", "delta"):
                a, bcol = variants[name], variants["global"]
                if a not in piv or bcol not in piv:
                    continue
                m = piv[[a, bcol]].dropna()
                if len(m) < 10:
                    continue
                nb = int(((m[a] == 1) & (m[bcol] == 0)).sum())
                nc = int(((m[a] == 0) & (m[bcol] == 1)).sum())
                p = sps.binomtest(nb, nb + nc, 0.5).pvalue if nb + nc else 1.0
                pa, pb = float(m[a].mean()), float(m[bcol].mean())
                paired.append({"family": base, "dataset": ds, "contrast": f"{name} vs global",
                               "n_matched": len(m), "success_variant": pa,
                               "success_global": pb, "diff_pp": 100 * (pa - pb),
                               "b_variant_wins": nb, "c_global_wins": nc,
                               "p_value": p, "cohens_h": float(S.cohens_h(pa, pb))})
    tab = pd.DataFrame(rows)
    pt = pd.DataFrame(paired)
    pt["p_holm"] = _holm(pt["p_value"].to_numpy())
    pt["significant_holm_0.05"] = pt["p_holm"] < 0.05
    save(tab, "pooling_success_by_family_dataset.csv")
    save(pt.sort_values(["family", "dataset"]), "pooling_paired_tests.csv")


def robustness(runs: pd.DataFrame) -> None:
    """robustness.
    
    Notes:
        - seed-to-seed spread
        - per-combination seed agreement
        - rank stability across nStart x nGain cells: Kendall's W
    """
    print("\n[6] robustness")
    greedy = runs[runs["acquisition"] == "greedy"].copy()
    greedy["combo"] = greedy["embedding"].astype(str) + " x " + greedy["model"].astype(str)

    seed_tab = (greedy.groupby("seed", observed=True)["success"]
                      .agg(n_runs="size", n_success="sum", success_ratio="mean").reset_index())
    lo, hi = S.wilson_ci(seed_tab["n_success"], seed_tab["n_runs"])
    seed_tab["wilson_lo"], seed_tab["wilson_hi"] = lo, hi
    seed_tab["population"] = "greedy"
    save(seed_tab, "robustness_seed_spread.csv")

    sc = greedy.pivot_table(index="combo", columns="seed", values="success", aggfunc="mean")
    sc["range_pp"] = 100 * (sc.max(axis=1) - sc.min(axis=1))
    sc["sd_pp"] = 100 * sc[S.SEEDS].std(axis=1)
    save(sc.reset_index(), "robustness_combo_seed_agreement.csv", si=True)

    full = greedy.groupby("combo", observed=True)["success"].mean().rename("full")
    lodo = {"full": full}
    for ds in S.DATASETS:
        lodo[f"without_{ds}"] = (greedy[greedy["dataset"] != ds]
                                 .groupby("combo", observed=True)["success"].mean())
    L = pd.DataFrame(lodo)
    R = L.rank(ascending=False)
    rows = []
    for c in L.columns[1:]:
        rho, p = sps.spearmanr(R["full"], R[c])
        tau, pt_ = sps.kendalltau(R["full"], R[c])
        rows.append({"held_out": c.replace("without_", ""), "spearman_rank_corr": rho,
                     "spearman_p": p, "kendall_tau": tau, "kendall_p": pt_,
                     "top1_full": R["full"].idxmin(), "top1_heldout": R[c].idxmin(),
                     "top1_unchanged": R["full"].idxmin() == R[c].idxmin(),
                     "max_rank_shift": float((R["full"] - R[c]).abs().max())})
    save(pd.DataFrame(rows), "robustness_leave_one_dataset_out.csv")
    save(L.join(R, rsuffix="_rank").reset_index(), "robustness_lodo_full_table.csv", si=True)

    cells = greedy.groupby(["n_start", "n_gain", "combo"], observed=True)["success"].mean()
    W = cells.unstack(level="combo")
    ranks = W.rank(axis=1, ascending=False)
    k, n = ranks.shape
    Rj = ranks.sum(axis=0).to_numpy()
    Sdev = float(((Rj - Rj.mean()) ** 2).sum())
    Wstat = 12 * Sdev / (k ** 2 * (n ** 3 - n))
    chi2 = k * (n - 1) * Wstat
    save(pd.DataFrame([{"kendalls_W": Wstat, "n_cells": k, "n_combinations": n,
                        "chi2": chi2, "df": n - 1,
                        "p_value": 1 - sps.chi2.cdf(chi2, n - 1),
                        "grouping": "nStart x nGain cells", "population": "greedy"}]),
         "robustness_kendalls_w.csv")
    S.write_numbers(population="block", update={
        "kendalls_w_nstart_ngain": float(Wstat),
        "seed_success_min": float(seed_tab["success_ratio"].min()),
        "seed_success_max": float(seed_tab["success_ratio"].max()),
        "seed_success_range_pp": float(
            100 * (seed_tab["success_ratio"].max() - seed_tab["success_ratio"].min())),
        "lodo_min_spearman": float(pd.DataFrame(rows)["spearman_rank_corr"].min()),
    })


def pareto(runs: pd.DataFrame) -> None:
    print("\n[7] cost-adjusted Pareto front")
    greedy = runs[runs["acquisition"] == "greedy"].copy()
    greedy["combo"] = greedy["embedding"].astype(str) + " x " + greedy["model"].astype(str)
    won = greedy[greedy["success"] == 1]
    t = (greedy.groupby(["combo", "embedding", "model"], observed=True)
               .agg(n_runs=("success", "size"), n_success=("success", "sum"),
                    success_ratio=("success", "mean"),
                    mean_wall_s=("wall_s", "mean"),
                    median_wall_s=("wall_s", "median"),
                    total_wall_s=("wall_s", "sum")).reset_index())
    cyc = (won.groupby("combo", observed=True)["n_cycles_completed"]
              .agg(median_cycles_to_success="median",
                   q1_cycles_to_success=lambda s: s.quantile(0.25),
                   q3_cycles_to_success=lambda s: s.quantile(0.75)).reset_index())
    t = t.merge(cyc, on="combo", how="left")
    lo, hi = S.wilson_ci(t["n_success"], t["n_runs"])
    t["wilson_lo"], t["wilson_hi"] = lo, hi
    t["cpu_hours_per_run"] = t["mean_wall_s"] / 3600.0
    t["successes_per_cpu_hour"] = t["n_success"] / (t["total_wall_s"] / 3600.0)

    for xcol, tag in (("cpu_hours_per_run", "cost"),
                      ("median_cycles_to_success", "cycles")):
        x, y = t[xcol].to_numpy(float), t["success_ratio"].to_numpy(float)
        front = np.ones(len(t), bool)
        for i in range(len(t)):
            if np.isnan(x[i]):
                front[i] = False
                continue
            front[i] = not np.any((x <= x[i]) & (y >= y[i]) & ((x < x[i]) | (y > y[i])))
        t[f"pareto_{tag}"] = front
    t["population"] = "greedy"
    save(t.sort_values("success_ratio", ascending=False), "pareto_combinations.csv")
    n_pc = int(t["pareto_cost"].sum())
    print(f"  {n_pc} combinations on the cost front, "
          f"{int(t['pareto_cycles'].sum())} on the cycles front")
    S.write_numbers(population="block", update={"pareto_n_on_cost_front": n_pc,
                     "pareto_n_on_cycles_front": int(t["pareto_cycles"].sum())})


def main() -> int:
    """main.
    
    Notes:
        - single stamp for the whole analysis run; the staleness gate compares artefacts
        - against this rather than against table mtimes, because figure scripts also
          write
    """
    from datetime import datetime, timezone
    S.write_numbers(population="block",
                    update={"analysis_run_utc": datetime.now(timezone.utc).isoformat()})
    runs = S.load_runs()
    print("=" * 88)
    print(f"STAGE 2 - STATISTICS   {len(runs):,} runs")
    print("=" * 88)
    run_bootstrap(runs)
    fit_glmm(runs)
    variance_decomposition(runs)
    mcnemar_matrix(runs)
    pooling_contrast(runs)
    robustness(runs)
    pareto(runs)
    print("\ndone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
