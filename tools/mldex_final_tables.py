# MLDEx - Final-analysis tables for the MLDEx paper
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Final-analysis tables for the MLDEx paper.

One script, one population, every number the manuscript quotes. Reads the run-level table
from ``mldex_reduce.py`` and writes CSVs to ``results/derived/final/`` that
``mldex_final_figures.py`` plots. No plotting here, so it runs in an environment with
statsmodels but without matplotlib.

Population (all stated in the paper's Methods)
    * gaussian_process excluded: dropped mid-campaign (preregistration section 5), 63.7%
      coverage, uneven by library.
    * Runs whose starting set already holds a primary-endpoint target are excluded. The
      uniform seed draw removes only variants at or above 0.95 of the maximum, so at the
      top-0.1% endpoint a draw of n_start variants contains a target with probability
      1 - 0.999^n_start (up to 63% at n_start = 1,000). Those runs succeed before any model
      is fitted. The draw is shared by every arm of a scenario, so the exclusion conditions
      on a pre-treatment variable. Logged as a deviation in CHANGES.md.
    * 14 runs ended in a numerical failure (LinAlgError, RASK x Georgiev x linear at
      n_start = 1,000) and have no trajectory: complete-case, as in the earlier study.

Endpoints
    prim_at_A   primary target (top 0.1 percentile) reached within A acquired assays,
                A in 100..400. NaN where the arm cannot reach A within the 40-cycle cap
                or where the run stopped on the 0.95 target below the primary threshold
                (right-censored; GFP and STAB2 only).
    rmst400     assays to the primary target, capped at 400 (a continuous endpoint that
                does not saturate on easy libraries; lower is better).

Heterogeneity (pre-registered H1)
    Per-library GEE (independence working correlation) with CR2 bias-reduced standard
    errors, Cochran's Q summed over the coefficients of each factor block, I^2 with the
    Higgins-Thompson test-based interval. Fitted on the logit scale (pre-registered) and on
    the identity link (the collapsible risk-difference scale; immune to the quasi-complete
    separation that a 98%-success library can induce).

Author: Raj
License: MIT
"""
import argparse
import itertools
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import scipy.stats as sps

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mldex_estimators as FL  # noqa: E402  (factor_sd, paired_diff, boot_weights, md)
from mldex_config_guide import FAMILY, CHEAP, PLM  # noqa: E402

N_LINALG = 14        # Georgiev + OLS, RASK and STAB1
N_INCOMPLETE = 14    # SVR on GB1 pairs, outlived every allocation
RNG = np.random.default_rng(20261008)
SCEN = ["n_start", "n_gain", "seed"]
FACTORS = {"representation": "embedding", "regressor": "model", "acquisition": "acquisition",
           "batch": "n_gain", "n_start": "n_start"}
ENDPOINTS = ["prim_at_100", "prim_at_400"]
BUDGETS = [100, 200, 300, 400]
LEV_CAP = 0.999


# ------------------------------------------------------------------ population
def load(path):
    r = pd.read_parquet(path)
    n_all = len(r)
    r = r[r["model"] != "gaussian_process"].copy()
    r["first_acq"] = r["prim_cycle"] * r["n_gain"]            # NaN if never reached
    r["family"] = r["embedding"].map(FAMILY)
    for A in BUDGETS:
        reach = (r["first_acq"] <= A).astype(float)
        censored = ((r["success"] == 1) & (r["thr_prim"] > 0.95) & r["prim_cycle"].isna()
                    & (r["n_cycles_used"] * r["n_gain"] <= A))
        reach[censored] = np.nan
        reach[r["n_gain"] * 40 < A] = np.nan
        r[f"prim_at_{A}"] = reach
    r["rmst400"] = r["first_acq"].fillna(1e9).clip(upper=400)
    r.loc[r["n_gain"] * 40 < 400, "rmst400"] = np.nan
    return r, n_all


# ------------------------------------------------------------------ CR2 / I^2
def cr2_bse(X, y, g, beta, logit=True):
    """CR0 and CR2 (bias-reduced linearisation) standard errors.

    Adapted from analysis/32_cr2_heterogeneity.py of the four-library study. For the
    identity link the weights are 1 and the score residual is y - X beta.
    """
    if logit:
        mu = 1.0 / (1.0 + np.exp(-(X @ beta)))
        w = np.clip(mu * (1.0 - mu), 1e-10, None)
    else:
        mu = X @ beta
        w = np.ones(len(y))
    rw = np.sqrt(w)
    M = np.linalg.pinv((X * w[:, None]).T @ X)
    ev, V = np.linalg.eigh((M + M.T) / 2)
    L = V @ np.diag(np.sqrt(np.clip(ev, 0, None)))
    p = X.shape[1]
    meat0, meat2, worst = np.zeros((p, p)), np.zeros((p, p)), 0.0
    for key in pd.unique(g):
        i = np.flatnonzero(g == key)
        Xt = X[i] * rw[i][:, None]
        s = (y[i] - mu[i]) / rw[i]
        u0 = Xt.T @ s
        meat0 += np.outer(u0, u0)
        Z = Xt @ L
        lam, Qv = np.linalg.eigh(((Z.T @ Z) + (Z.T @ Z).T) / 2)
        lam = np.clip(lam, 0.0, LEV_CAP)
        worst = max(worst, float(lam.max()))
        keep = lam > 1e-12
        P = Z @ (Qv[:, keep] / np.sqrt(lam[keep]))
        adj = s + P @ (((1.0 - lam[keep]) ** -0.5 - 1.0) * (P.T @ s))
        u2 = Xt.T @ adj
        meat2 += np.outer(u2, u2)
    d0 = np.sqrt(np.clip(np.diag(M @ meat0 @ M), 0, None))
    d2 = np.sqrt(np.clip(np.diag(M @ meat2 @ M), 0, None))
    return d0, d2, worst


def i2_ci(Q, df):
    """Higgins-Thompson test-based interval for I^2."""
    if df <= 0 or Q <= 0:
        return np.nan, np.nan, np.nan
    i2 = max(0.0, (Q - df) / Q)
    H = max(np.sqrt(Q / df), 1.0)
    if Q > df:
        se = 0.5 * (np.log(Q) - np.log(df)) / (np.sqrt(2 * Q) - np.sqrt(2 * df - 1))
    elif df > 2:
        se = np.sqrt(1.0 / (2 * (df - 2)) * (1 - 1.0 / (3 * (df - 2) ** 2)))
    else:
        return i2, np.nan, np.nan
    lo = max(1.0, np.exp(np.log(H) - 1.96 * se))
    hi = np.exp(np.log(H) + 1.96 * se)
    return i2, (lo ** 2 - 1) / lo ** 2, (hi ** 2 - 1) / hi ** 2


def design(d, drop_random):
    cols = {"embedding": "rep", "model": "reg", "acquisition": "acq", "n_gain": "gain",
            "n_start": "start"}
    x = d[list(cols)].copy()
    if drop_random:
        x = x[x["acquisition"] != "random"]
    x = x.rename(columns=cols)
    X = pd.get_dummies(x.astype(str), drop_first=True, dtype=float)
    X.insert(0, "const", 1.0)
    return X, x.index


def fit_library(d, endpoint, logit, drop_random):
    d = d.dropna(subset=[endpoint])
    X, idx = design(d, drop_random)
    d = d.loc[idx]
    y = d[endpoint].to_numpy(float)
    g = (d["n_start"] * 1000 + d["n_gain"]).to_numpy()
    Xa = X.to_numpy(float)
    if logit:
        import statsmodels.api as sm
        m = sm.GEE(y, Xa, groups=g, family=sm.families.Binomial(),
                   cov_struct=sm.cov_struct.Independence())
        res = m.fit(maxiter=60)
        beta = np.asarray(res.params, float)
        ok = bool(np.all(np.isfinite(beta)) and np.abs(beta).max() < 15)
    else:
        beta = np.linalg.lstsq(Xa, y, rcond=None)[0]
        ok = True
    s0, s2, worst = cr2_bse(Xa, y, g, beta, logit=logit)
    return (pd.Series(beta, index=X.columns), pd.Series(s0, index=X.columns),
            pd.Series(s2, index=X.columns), worst, ok, len(y))


BLOCKS = {"representation": "rep_", "regressor": "reg_", "acquisition": "acq_",
          "batch": "gain_", "n_start": "start_"}


def heterogeneity(el, libs, endpoint, logit, drop_random):
    par, se0, se2, rows_fit = {}, {}, {}, []
    for lib in libs:
        b, a, c, w, ok, n = fit_library(el[el["dataset"] == lib], endpoint, logit, drop_random)
        par[lib], se0[lib], se2[lib] = b, a, c
        rows_fit.append(dict(dataset=lib, endpoint=endpoint, logit=logit, guided_only=drop_random,
                             n=n, worst_leverage=w, converged_sane=ok,
                             median_cr2_over_cr0=float(np.nanmedian(c / a.replace(0, np.nan)))))
    out = []
    for fac, pre in BLOCKS.items():
        if drop_random and fac == "acquisition":
            pass
        keys = sorted({k for lib in libs for k in par[lib].index if k.startswith(pre)})
        res = {}
        for tag, se in (("cr0", se0), ("cr2", se2)):
            Q, df_ = 0.0, 0
            for k in keys:
                bk = np.array([par[l].get(k, np.nan) for l in libs], float)
                sk = np.array([se[l].get(k, np.nan) for l in libs], float)
                ok = np.isfinite(bk) & np.isfinite(sk) & (sk > 0)
                if ok.sum() < 2:
                    continue
                wk = 1.0 / sk[ok] ** 2
                Q += float((wk * (bk[ok] - (wk * bk[ok]).sum() / wk.sum()) ** 2).sum())
                df_ += int(ok.sum() - 1)
            i2, lo, hi = i2_ci(Q, df_)
            res[tag] = (Q, df_, float(sps.chi2.sf(Q, df_)) if df_ > 0 else np.nan, i2, lo, hi)
        out.append(dict(endpoint=endpoint, logit=logit, guided_only=drop_random, factor=fac,
                        df=res["cr2"][1], Q_cr0=res["cr0"][0], i2_cr0=res["cr0"][3],
                        Q_cr2=res["cr2"][0], p_cr2=res["cr2"][2], i2_cr2=res["cr2"][3],
                        i2_lo=res["cr2"][4], i2_hi=res["cr2"][5]))
    return pd.DataFrame(out), pd.DataFrame(rows_fit)


# ------------------------------------------------------------------ inference helpers
def sign_flip_exact(d):
    """Exact two-sided sign-flip randomisation test on a vector of library-level differences."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    stat = np.abs((signs * d).mean(axis=1))
    return float((stat >= abs(d.mean()) - 1e-15).mean()), n


def wild_cluster(cells, n_draw=20000):
    """Rademacher wild-cluster test on the library-balanced mean of cluster-level differences.

    ``cells``: DataFrame with columns dataset, diff (one row per (library, n_start, seed)
    cluster). Under the null of no effect each cluster's difference is exchangeable in sign.
    """
    libs = cells["dataset"].to_numpy()
    d = cells["diff"].to_numpy(float)
    u = {l: np.flatnonzero(libs == l) for l in np.unique(libs)}

    def stat(v):
        return np.mean([v[i].mean() for i in u.values()])
    obs = stat(d)
    ge = 0
    for _ in range(n_draw):
        s = RNG.choice([-1.0, 1.0], size=len(d))
        ge += abs(stat(s * d)) >= abs(obs) - 1e-15
    return obs, (ge + 1) / (n_draw + 1)


def lib_balanced_diff(el, col, a, b, endpoint, pair_keys):
    """Paired difference a - b on `col`, per library and per cluster."""
    x = el.dropna(subset=[endpoint])
    x = x[x[col].isin([a, b])]
    cell = x.groupby(pair_keys + [col])[endpoint].mean().unstack(col).dropna(subset=[a, b])
    cell["diff"] = cell[a] - cell[b]
    cell = cell.reset_index()
    per_lib = cell.groupby("dataset")["diff"].mean()
    cl = cell.groupby(["dataset", "n_start", "seed"])["diff"].mean().reset_index()
    return per_lib, cl


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--covariates", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-gee", action="store_true")
    args = ap.parse_args()
    out = args.out
    os.makedirs(out, exist_ok=True)
    info = {}

    runs, n_all = load(args.runs)
    el = runs[~runs["prim_at_start"]].copy()
    guided = el[el["acquisition"] != "random"]
    libs = sorted(el["dataset"].unique())
    cov = pd.read_csv(args.covariates).set_index("library")
    thr = pd.read_csv(args.runs.replace(".parquet", "_thresholds.csv"), index_col=0)
    info.update(n_runs_total=int(n_all), n_runs_nonGP=int(len(runs)), n_runs_eligible=int(len(el)),
                n_runs_guided_eligible=int(len(guided)), n_libraries=len(libs))
    print(f"runs {n_all:,}; non-GP {len(runs):,}; eligible {len(el):,}; guided {len(guided):,}",
          flush=True)

    # ---- T0 population / library table
    g1 = guided[guided["acquisition"] == "greedy"]
    pop = pd.DataFrame({
        "type": cov["library_type"], "n_variants": thr["n_loaded"].astype(int),
        "n_primary_targets": thr["n_prim_targets"].astype(int),
        "n_secondary_targets": thr["n_sec_targets"].astype(int),
        "epistasis": cov["epistasis_rank"], "max_order": cov["max_mutation_order"],
        "runs_nonGP": runs.groupby("dataset").size(),
        "start_has_target_pct": 100 * runs.groupby("dataset")["prim_at_start"].mean(),
        "runs_eligible": el.groupby("dataset").size(),
        "greedy_A100": g1.groupby("dataset")["prim_at_100"].mean(),
        "greedy_A400": g1.groupby("dataset")["prim_at_400"].mean(),
        "ei_A400": el[el.acquisition == "ei"].groupby("dataset")["prim_at_400"].mean(),
        "random_A400": el[el.acquisition == "random"].groupby("dataset")["prim_at_400"].mean(),
        "greedy_rmst400": g1.groupby("dataset")["rmst400"].mean(),
    })
    pop.to_csv(f"{out}/T0_libraries.csv")
    sn = runs.groupby("n_start")["prim_at_start"].mean()
    sn.rename("start_has_target").to_csv(f"{out}/T0_start_target_by_nstart.csv")
    print("T0 done", flush=True)

    # ---- T1 factor influence per library, three endpoints
    rows = []
    for ep in ["prim_at_100", "prim_at_400", "rmst400"]:
        for lib in libs:
            x = guided[guided["dataset"] == lib]
            for f, col in FACTORS.items():
                if f == "acquisition":
                    xs = x
                else:
                    xs = x
                est, bs, _ = FL.factor_sd(xs, col, ep)
                rows.append(dict(endpoint=ep, dataset=lib, factor=f, sd=est,
                                 se=float(np.nanstd(bs)),
                                 lo=float(np.nanpercentile(bs, 2.5)),
                                 hi=float(np.nanpercentile(bs, 97.5))))
    fs = pd.DataFrame(rows)
    fs["rank"] = fs.groupby(["endpoint", "dataset"])["sd"].rank(ascending=False)
    fs.to_csv(f"{out}/T1_factor_sd_by_library.csv", index=False)
    summ = []
    for ep, s in fs.groupby("endpoint"):
        w = s.pivot(index="dataset", columns="factor", values="sd")
        rk = s.pivot(index="dataset", columns="factor", values="rank")
        order = w.apply(lambda r: " > ".join(r.sort_values(ascending=False).index), axis=1)
        m, n = rk.shape[1], rk.shape[0]
        R = rk.sum(axis=0)
        W = 12 * ((R - R.mean()) ** 2).sum() / (n ** 2 * (m ** 3 - m))
        dom = w.idxmax(axis=1).value_counts().to_dict()
        summ.append(dict(endpoint=ep, distinct_orderings=int(order.nunique()), libraries=n,
                         kendall_w=W, **{f"dominant_{k}": v for k, v in dom.items()}))
    pd.DataFrame(summ).to_csv(f"{out}/T1_ordering_summary.csv", index=False)
    print(pd.DataFrame(summ).to_string(index=False), flush=True)

    # ---- T2 confirmatory heterogeneity (CR2 GEE)
    if not args.skip_gee:
        H, F = [], []
        for ep in ENDPOINTS:
            for logit in (False, True):
                for drop_random in (False, True):
                    h, f = heterogeneity(el, libs, ep, logit, drop_random)
                    H.append(h)
                    F.append(f)
                    print(f"  GEE {ep} logit={logit} guided={drop_random} done", flush=True)
        H, F = pd.concat(H), pd.concat(F)
        H.to_csv(f"{out}/T2_heterogeneity_cr2.csv", index=False)
        F.to_csv(f"{out}/T2_gee_fit_diagnostics.csv", index=False)

    # ---- T3 transfer: between-library agreement of level rankings, split-half reliability
    agree = []
    for ep in ENDPOINTS:
        for fname, col in [("representation", "embedding"), ("family", "family"),
                           ("regressor", "model"), ("n_start", "n_start"), ("batch", "n_gain"),
                           ("acquisition", "acquisition")]:
            per = guided.groupby([col, "dataset"])[ep].mean().unstack()
            if per.shape[0] < 3:
                continue
            C = per.corr(method="spearman").to_numpy()
            iu = np.triu_indices_from(C, 1)
            v = C[iu][np.isfinite(C[iu])]
            agree.append(dict(endpoint=ep, factor=fname, n_levels=per.shape[0],
                              median_rho=float(np.median(v)), q25=float(np.percentile(v, 25)),
                              q75=float(np.percentile(v, 75)), frac_negative=float((v < 0).mean())))
    pd.DataFrame(agree).to_csv(f"{out}/T3_between_library_agreement.csv", index=False)
    g1c = g1[g1["embedding"] != "esmc_600m"].copy()
    g1c["combo"] = g1c["embedding"] + "+" + g1c["model"]
    rel = []
    for ep in ENDPOINTS:
        for lib, x in g1c.groupby("dataset"):
            a = x[x.seed == 42].groupby("combo")[ep].mean()
            b = x[x.seed != 42].groupby("combo")[ep].mean()
            j = pd.concat([a, b], axis=1).dropna()
            rel.append(dict(endpoint=ep, dataset=lib,
                            seed_split_half_rho=float(sps.spearmanr(j.iloc[:, 0], j.iloc[:, 1])[0])))
    pd.DataFrame(rel).to_csv(f"{out}/T3_within_library_reliability.csv", index=False)
    print("T3 agreement done", flush=True)

    # ---- T4 leave-one-library-out transfer of the selected combination
    lolo = []
    for ep in ENDPOINTS:
        per = g1c.groupby(["combo", "dataset"])[ep].mean().unstack()
        for h in per.columns:
            pick = per.drop(columns=h).mean(axis=1).idxmax()
            col = per[h]
            fam_pick = (per.drop(columns=h).assign(
                fam=[FAMILY[c.split("+")[0]] for c in per.index]).groupby("fam").mean().mean(axis=1))
            lolo.append(dict(endpoint=ep, held_out=h, picked=pick,
                             held_out_rank=float(col.rank(ascending=False)[pick]),
                             n_combos=len(col), picked_success=col[pick], oracle=col.max(),
                             median_combo=col.median(), worst=col.min(),
                             top5_mean=col[per.drop(columns=h).mean(axis=1)
                                           .sort_values(ascending=False).index[:5]].mean(),
                             random_expected=col.mean()))
    L = pd.DataFrame(lolo)
    L.to_csv(f"{out}/T4_lolo.csv", index=False)
    print(L.groupby("endpoint")[["held_out_rank", "picked_success", "oracle", "median_combo"]]
          .mean().round(3).to_string(), flush=True)

    # ---- T5 budget rules: curves, contrasts, exact tests
    curves = []
    for lib in libs + ["POOLED"]:
        x = el if lib == "POOLED" else el[el["dataset"] == lib]
        for ng in (10, 20, 50, 100):
            for A in range(ng, min(40 * ng, 1000) + 1, ng):
                if A % 10:
                    continue
                s = x[(x["n_gain"] == ng) & (x["acquisition"] != "random")]
                reach = (s["first_acq"] <= A).astype(float)
                cens = ((s["success"] == 1) & (s["thr_prim"] > 0.95) & s["prim_cycle"].isna()
                        & (s["n_cycles_used"] * s["n_gain"] <= A))
                reach[cens] = np.nan
                curves.append(dict(dataset=lib, n_gain=ng, budget=A, success=float(reach.mean()),
                                   n=int(reach.notna().sum())))
    pd.DataFrame(curves).to_csv(f"{out}/T5_budget_curves.csv", index=False)

    ctr = []
    pair_b = ["dataset", "n_start", "seed", "embedding", "model", "acquisition"]
    pair_a = ["dataset", "n_start", "n_gain", "seed", "embedding", "model"]
    tests = [("batch 10 minus 100", "n_gain", 10, 100, f"prim_at_{A}", pair_b) for A in BUDGETS]
    tests += [("batch 10 minus 20", "n_gain", 10, 20, "prim_at_400", pair_b),
              ("batch 10 minus 50", "n_gain", 10, 50, "prim_at_400", pair_b),
              ("batch 50 minus 100", "n_gain", 50, 100, "prim_at_400", pair_b),
              ("greedy minus EI", "acquisition", "greedy", "ei", "prim_at_400", pair_a),
              ("greedy minus EI", "acquisition", "greedy", "ei", "prim_at_100", pair_a),
              ("batch 10 minus 100 (RMST, assays)", "n_gain", 10, 100, "rmst400", pair_b),
              ("greedy minus EI (RMST, assays)", "acquisition", "greedy", "ei", "rmst400", pair_a)]
    for name, col, a, b, ep, pk in tests:
        src = guided if col == "n_gain" else guided
        per_lib, cl = lib_balanced_diff(src, col, a, b, ep, pk)
        p_sf, n = sign_flip_exact(per_lib.to_numpy())
        obs, p_w = wild_cluster(cl)
        # scenario-cluster bootstrap of the library-balanced mean
        bs = []
        for _ in range(2000):
            m = []
            for lib, c in cl.groupby("dataset"):
                m.append(c["diff"].to_numpy()[RNG.integers(0, len(c), len(c))].mean())
            bs.append(np.mean(m))
        ctr.append(dict(contrast=name, endpoint=ep, mean_diff=float(per_lib.mean()),
                        ci_lo=float(np.percentile(bs, 2.5)), ci_hi=float(np.percentile(bs, 97.5)),
                        n_libs=n, libs_positive=int((per_lib > 0).sum()),
                        libs_negative=int((per_lib < 0).sum()), p_signflip_exact=p_sf,
                        p_wild_cluster=p_w))
        per_lib.rename(f"{name}|{ep}").to_csv(f"{out}/T5_per_library_{len(ctr):02d}.csv")
    C = pd.DataFrame(ctr)
    C.to_csv(f"{out}/T5_contrasts.csv", index=False)
    print(C.round(4).to_string(index=False), flush=True)

    # crossover budget per library: linear interpolation of the (10 - 100) difference
    cx = []
    cv = pd.read_csv(f"{out}/T5_budget_curves.csv")
    for lib in libs + ["POOLED"]:
        s = cv[(cv.dataset == lib) & cv.budget.isin([100, 200, 300, 400])]
        a = s[s.n_gain == 10].set_index("budget")["success"]
        b = s[s.n_gain == 100].set_index("budget")["success"]
        d = (a - b).reindex([100, 200, 300, 400])
        x = np.nan
        for i in range(3):
            if d.iloc[i] > 0 >= d.iloc[i + 1] or d.iloc[i] >= 0 > d.iloc[i + 1]:
                x = 100 * (i + 1) + 100 * d.iloc[i] / (d.iloc[i] - d.iloc[i + 1])
                break
        cx.append(dict(dataset=lib, diff_100=d.iloc[0], diff_200=d.iloc[1], diff_300=d.iloc[2],
                       diff_400=d.iloc[3], crossover_assays=x))
    pd.DataFrame(cx).to_csv(f"{out}/T5_crossover.csv", index=False)

    # pitfall: as-terminated vs matched-budget batch effect (the resource held fixed)
    pit = []
    for ep, lab in [("prim_final", "as terminated (cycle cap)"),
                    ("prim_at_400", "matched at 400 assays")]:
        sub = guided.dropna(subset=[ep])
        t = sub.groupby(["dataset", "n_gain"])[ep].mean().unstack()
        span = (t.max(axis=1) - t.min(axis=1))
        pit.append(dict(scoring=lab, mean_batch_span_pp=100 * span.mean(),
                        max_batch_span_pp=100 * span.max(),
                        mean_diff_10_minus_100_pp=100 * (t[10] - t[100]).mean()))
    pd.DataFrame(pit).to_csv(f"{out}/T5_pitfall_resource.csv", index=False)

    # ---- T6 PLM-vs-cheap, per library signs
    x = g1[g1["family"].isin(PLM | CHEAP) & (g1["embedding"] != "esmc_600m")].copy()
    x["grp"] = np.where(x["family"].isin(PLM), "P", "C")
    gaps = []
    for ep in ENDPOINTS:
        c = x.dropna(subset=[ep]).groupby(["dataset", "n_start", "n_gain", "seed", "model", "grp"])[ep] \
            .mean().unstack("grp").dropna()
        c["gap"] = c["P"] - c["C"]
        c = c.reset_index()
        for by in ("n_start", "model", "n_gain"):
            t = c.groupby(["dataset", by])["gap"].mean().reset_index()
            for lev, tt in t.groupby(by):
                per_lib = tt.set_index("dataset")["gap"]
                p_sf, n = sign_flip_exact(per_lib.to_numpy()) if len(per_lib) >= 4 else (np.nan, len(per_lib))
                gaps.append(dict(endpoint=ep, by=by, level=lev, mean_gap=float(per_lib.mean()),
                                 n_libs=n, libs_plm_better=int((per_lib > 0).sum()),
                                 p_signflip=p_sf))
    pd.DataFrame(gaps).to_csv(f"{out}/T6_plm_gap_by_library_signs.csv", index=False)

    # ---- T7 landscape covariates with multiplicity control (H2, H3, exploratory)
    w1 = fs[fs.endpoint == "prim_at_400"].pivot(index="dataset", columns="factor", values="sd") \
        .add_prefix("sd_")
    cons = C.set_index(["contrast", "endpoint"])
    sub = {}
    for k, v in {"batch_100": ("batch 10 minus 100", "prim_at_100"),
                 "batch_400": ("batch 10 minus 100", "prim_at_400"),
                 "greedy_ei": ("greedy minus EI", "prim_at_400")}.items():
        pass
    tmp = {}
    for i, (name, col, a, b, ep, pk) in enumerate(tests, 1):
        if name in ("batch 10 minus 100", "greedy minus EI") and ep in ("prim_at_100", "prim_at_400"):
            tmp[f"{name.replace(' ', '_')}_{ep}"] = pd.read_csv(
                f"{out}/T5_per_library_{i:02d}.csv", index_col=0).iloc[:, 0]
    outc = w1.join(pd.DataFrame(tmp))
    # difficulty at the SECONDARY endpoint on guided arms (H2): no starting-set targets exist
    # at 0.95 of the maximum, so every guided run is eligible there
    allg = runs[runs["acquisition"] != "random"]
    sec = allg.groupby("dataset")["sec_at_400"].mean().rename("difficulty_secondary_A400")
    outc = outc.join(sec)
    dens = (thr["n_sec_targets"] / thr["n_loaded"] * 1e5).rename("density_secondary_per1e5")
    covs = cov[["size", "epistasis_rank", "local_optima_per_1e5", "navigability",
                "connected_fraction", "dynamic_range_iqr", "frac_multi_mutant",
                "n_positions_mutated", "budget_fraction_pct"]].join(dens)
    rows = []
    for c in covs.columns:
        for y in outc.columns:
            j = outc[[y]].join(covs[[c]]).dropna()
            if len(j) >= 6 and j[c].nunique() > 2:
                rho, p = sps.spearmanr(j[c], j[y])
                rows.append(dict(covariate=c, outcome=y, rho=rho, p=p, n=len(j)))
    R = pd.DataFrame(rows)
    # Holm over every test run
    order = R["p"].argsort().to_numpy()
    m = len(R)
    holm = np.empty(m)
    run_max = 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, min(1.0, (m - rank) * R["p"].iloc[i]))
        holm[i] = run_max
    R["p_holm"] = holm
    R.sort_values("p").to_csv(f"{out}/T7_covariates.csv", index=False)
    h2 = R[(R.covariate == "density_secondary_per1e5") & (R.outcome == "difficulty_secondary_A400")]
    info["H2_density_vs_difficulty_rho"] = float(h2["rho"].iloc[0]) if len(h2) else None
    info["H2_density_vs_difficulty_p"] = float(h2["p"].iloc[0]) if len(h2) else None
    info["n_covariate_tests"] = int(m)
    info["min_p_holm"] = float(R["p_holm"].min())
    outc.join(covs).to_csv(f"{out}/T7_library_summary.csv")

    # ---- T8 scenarios absent from the corpus (complete-case bound)
    # Two disjoint sets, neither of which carries a trajectory:
    #   * LinAlgError  -- Georgiev + ordinary least squares on a singular design matrix,
    #     on RASK and STAB1, at every initial set size. Recorded, with no trajectory.
    #   * never ran    -- SVR on GB1 pairs, where kernel inference over a 536,962-variant
    #     pool costs 1-3 h per cycle and the runs outlived every allocation.
    # Re-verify the second against tools/leipzig_shard_status.py before submission.
    full = pd.read_parquet(args.runs)
    info["n_numerical_failures_absent"] = N_LINALG
    info["n_incomplete_absent"] = N_INCOMPLETE
    info["n_runs_designed"] = len(full) + N_LINALG + N_INCOMPLETE
    info["failure_bound_pp"] = (100 * (N_LINALG + N_INCOMPLETE)
                                / (len(full) + N_LINALG + N_INCOMPLETE))
    with open(f"{out}/final_info.json", "w") as fh:
        json.dump(info, fh, indent=2, default=float)
    print(json.dumps(info, indent=2, default=float))


if __name__ == "__main__":
    main()
