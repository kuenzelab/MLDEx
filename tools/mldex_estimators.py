# MLDEx - The estimators every later table is built from, and a descriptive pass that uses them
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""The estimators every later table is built from, and a descriptive pass that uses them.

Imported by `mldex_final_tables.py` for `factor_sd`, `paired_diff`, `boot_weights` and `md`,
so the confirmatory tables and the descriptive pass cannot drift apart. Run directly, it
writes the descriptive report that first established what the corpus supports.

The population and the estimators are defined here once, and the choices behind them are
deliberate departures from a naive reading of the pre-registration:

- Runs whose starting set already holds a primary-endpoint target are excluded. The seed draw
  removes only variants at or above 0.95 of the maximum, so at the top-0.1% endpoint a
  uniform draw of 1,000 contains a target ~63% of the time. The draw is shared by every arm
  of a scenario, so the exclusion conditions on a pre-treatment variable.
- The main endpoint is the primary target reached within A acquired assays (matched budget),
  because as-terminated success lets a 4,000-assay arm find a top-0.1% variant by chance.
- Factor influence is the between-level SD of marginal success (risk-difference scale), with
  scenario-cluster bootstrap intervals; I^2 is computed on those SDs across libraries.
- gaussian_process is excluded (dropped mid-campaign, uneven coverage).

Usage:
    python tools/mldex_estimators.py --runs results/derived/mldex_runs.parquet \
        --covariates tables/landscape_covariates.csv --out results/derived/first_look

Author: Raj
License: MIT
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

FACTORS = {"representation": "embedding", "regressor": "model", "acquisition": "acquisition",
           "batch": "n_gain", "n_start": "n_start"}
SCEN = ["n_start", "n_gain", "seed"]
B = 500
RNG = np.random.default_rng(20260925)


def md(df, index=True):
    """Markdown table without the optional `tabulate` dependency."""
    df = df.reset_index() if index else df
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep] + body)


def boot_weights(n_clusters, b=B):
    w = RNG.multinomial(n_clusters, np.full(n_clusters, 1 / n_clusters), size=b).astype(float)
    return np.vstack([np.ones(n_clusters), w])  # row 0 = point estimate


def factor_sd(d, col, endpoint, clusters=SCEN):
    """Between-level SD of marginal success, with its scenario-bootstrap distribution."""
    x = d.dropna(subset=[endpoint])
    key = x.groupby(clusters, sort=False).ngroup().to_numpy()
    lev, lev_idx = np.unique(x[col].to_numpy(), return_inverse=True)
    S, L = key.max() + 1, len(lev)
    sums = np.zeros((S, L)); cnts = np.zeros((S, L))
    np.add.at(sums, (key, lev_idx), x[endpoint].to_numpy())
    np.add.at(cnts, (key, lev_idx), 1)
    W = boot_weights(S)
    with np.errstate(invalid="ignore", divide="ignore"):
        means = (W @ sums) / (W @ cnts)
    sd = np.nanstd(means, axis=1, ddof=1)
    return sd[0], sd[1:], dict(zip(lev, means[0]))


def paired_diff(d, col, a, b, pair_keys, cluster_keys, endpoint):
    """Mean of (a - b) over matched cells, bootstrapped over clusters."""
    x = d.dropna(subset=[endpoint])
    x = x[x[col].isin([a, b])]
    p = x.pivot_table(index=pair_keys, columns=col, values=endpoint, aggfunc="mean")
    if a not in p or b not in p:
        return np.nan, np.nan, np.nan, 0
    p = p.dropna(subset=[a, b])
    if p.empty:
        return np.nan, np.nan, np.nan, 0
    diff = (p[a] - p[b]).reset_index()
    key = diff.groupby(cluster_keys, sort=False).ngroup().to_numpy()
    S = key.max() + 1
    s = np.bincount(key, weights=diff[0].to_numpy(), minlength=S)
    c = np.bincount(key, minlength=S).astype(float)
    W = boot_weights(S)
    est = (W @ s) / (W @ c)
    lo, hi = np.nanpercentile(est[1:], [2.5, 97.5])
    return est[0], lo, hi, S


def i_squared(theta, se):
    ok = np.isfinite(theta) & np.isfinite(se) & (se > 0)
    theta, se = theta[ok], se[ok]
    w = 1 / se ** 2
    mu = (w * theta).sum() / w.sum()
    q = (w * (theta - mu) ** 2).sum()
    k = len(theta)
    i2 = max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0
    return i2, q, stats.chi2.sf(q, k - 1), k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--covariates", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--endpoint", default="prim_at_400")
    ap.add_argument("--guided-only", action="store_true",
                    help="drop the random arm: acquisition becomes greedy vs EI, and the "
                         "modelling factors are not diluted by runs that never consult them")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    E = args.endpoint

    runs = pd.read_parquet(args.runs)
    runs = runs[runs["model"] != "gaussian_process"]
    d = runs[~runs["prim_at_start"]].copy()
    if args.guided_only:
        d = d[d["acquisition"] != "random"]
    libs = sorted(d["dataset"].unique())
    lines = [f"# MLDEx first look (provisional)\n",
             f"Runs (non-GP): {len(runs):,}; eligible (no target in starting set): {len(d):,} "
             f"({100 * len(d) / len(runs):.1f}%). Endpoint: `{E}`. "
             f"Guided arms only: {args.guided_only}.\n"]

    # 1. success by library and policy, against a random-sampling expectation
    thr = pd.read_csv(args.runs.replace(".parquet", "_thresholds.csv"), index_col=0)
    t1 = d.groupby(["dataset", "acquisition"])[E].mean().unstack()
    for A in (100, 400):
        p = thr["n_prim_targets"] / thr["n_loaded"]
        t1[f"random_expect_{A}"] = 1 - (1 - p) ** A
    t1.to_csv(f"{args.out}/success_by_library_policy.csv")
    lines += ["## 1. Success by library and policy\n", md(t1), ""]

    # 2. factor influence per library + heterogeneity
    rows, boots = [], {}
    for lib in libs:
        x = d[d["dataset"] == lib]
        for f, col in FACTORS.items():
            est, bs, _ = factor_sd(x, col, E)
            rows.append(dict(dataset=lib, factor=f, sd=est, se=np.nanstd(bs),
                             lo=np.nanpercentile(bs, 2.5), hi=np.nanpercentile(bs, 97.5)))
    fs = pd.DataFrame(rows)
    fs["rank"] = fs.groupby("dataset")["sd"].rank(ascending=False)
    fs.to_csv(f"{args.out}/factor_sd_by_library.csv", index=False)
    wide = fs.pivot(index="dataset", columns="factor", values="sd")
    wide["dominant"] = wide.idxmax(axis=1)
    order = wide.drop(columns="dominant").apply(
        lambda r: " > ".join(r.sort_values(ascending=False).index), axis=1)
    wide["ordering"] = order
    lines += ["## 2. Factor influence (between-level SD of success) per library\n",
              md(wide), "",
              f"Distinct orderings: {order.nunique()} of {len(order)} libraries. "
              f"Dominant factor counts: {wide['dominant'].value_counts().to_dict()}\n"]
    het = []
    for f in FACTORS:
        s = fs[fs["factor"] == f]
        i2, q, p, k = i_squared(s["sd"].to_numpy(), s["se"].to_numpy())
        het.append(dict(factor=f, I2=i2, Q=q, p=p, k=k, mean_sd=s["sd"].mean(),
                        min_sd=s["sd"].min(), max_sd=s["sd"].max()))
    het = pd.DataFrame(het)
    het.to_csv(f"{args.out}/heterogeneity.csv", index=False)
    rk = fs.pivot(index="dataset", columns="factor", values="rank")
    m, n = rk.shape[1], rk.shape[0]
    R = rk.sum(axis=0)
    kendall_w = 12 * ((R - R.mean()) ** 2).sum() / (n ** 2 * (m ** 3 - m))
    lines += ["### Heterogeneity of factor influence across libraries\n",
              md(het, index=False), "",
              f"Kendall's W (agreement of factor rankings across libraries): {kendall_w:.3f}\n"]

    # 3. key contrasts per library
    cells = ["n_start", "n_gain", "seed", "embedding", "model"]
    ct = []
    for lib in ["POOLED"] + libs:
        x = d if lib == "POOLED" else d[d["dataset"] == lib]
        pk = (["dataset"] if lib == "POOLED" else []) + cells
        ck = (["dataset"] if lib == "POOLED" else []) + SCEN
        g_ei = paired_diff(x, "acquisition", "greedy", "ei", pk, ck, E)
        g_rd = paired_diff(x, "acquisition", "greedy", "random", pk, ck, E)
        bk = (["dataset"] if lib == "POOLED" else []) + ["n_start", "seed", "embedding",
                                                          "model", "acquisition"]
        bc = (["dataset"] if lib == "POOLED" else []) + ["n_start", "seed"]
        b100 = paired_diff(x, "n_gain", 10, 100, bk, bc, "prim_at_100")
        b400 = paired_diff(x, "n_gain", 10, 100, bk, bc, "prim_at_400")
        ct.append(dict(dataset=lib,
                       greedy_minus_ei=g_ei[0], gei_lo=g_ei[1], gei_hi=g_ei[2],
                       greedy_minus_random=g_rd[0],
                       batch10_minus_100_at100=b100[0], b100_lo=b100[1], b100_hi=b100[2],
                       batch10_minus_100_at400=b400[0], b400_lo=b400[1], b400_hi=b400[2]))
    ct = pd.DataFrame(ct)
    ct.to_csv(f"{args.out}/key_contrasts.csv", index=False)
    lines += ["## 3. Key contrasts (paired, scenario-cluster bootstrap 95% CI)\n",
              md(ct, index=False), ""]

    # 4. combinations under greedy: library-balanced mean, worst library, cost
    g = d[d["acquisition"] == "greedy"]
    per = g.groupby(["embedding", "model", "dataset"])[E].mean().unstack()
    cost = runs.groupby(["embedding", "model"])["wall_s"].mean() / 3600
    combo = pd.DataFrame({"balanced_mean": per.mean(axis=1), "worst_library": per.min(axis=1),
                          "best_library": per.max(axis=1), "cpu_h_per_run": cost})
    combo["rank_mean"] = combo["balanced_mean"].rank(ascending=False)
    combo["rank_maximin"] = combo["worst_library"].rank(ascending=False)
    combo = combo.sort_values("balanced_mean", ascending=False)
    combo.to_csv(f"{args.out}/combinations_greedy.csv")
    top = per.max(axis=0)
    n_tied = (per >= top - 1e-12).sum(axis=0)
    lines += ["## 4. Representation x regressor under greedy\n",
              "Top 15 by library-balanced mean:\n",
              md(combo.head(15)), "",
              "Top 10 by worst-library success (maximin):\n",
              md(combo.sort_values("worst_library", ascending=False).head(10)),
              "", "Per-library best success and number of combinations tied at it: "
              + "; ".join(f"{k}: {top[k]:.3f} ({n_tied[k]} tied)" for k in top.index), ""]
    for f, col in (("representation", "embedding"), ("regressor", "model")):
        mm = g.groupby([col, "dataset"])[E].mean().unstack()
        mm["balanced_mean"] = mm.mean(axis=1)
        mm["worst"] = mm.drop(columns="balanced_mean").min(axis=1)
        mm = mm.sort_values("balanced_mean", ascending=False)
        mm.to_csv(f"{args.out}/{f}_by_library_greedy.csv")
        lines += [f"### {f} marginals (greedy)\n",
                  md(mm[["balanced_mean", "worst"]]), ""]

    # 5. landscape covariates vs what matters
    cov = pd.read_csv(args.covariates).set_index("library")
    summ = wide.drop(columns=["dominant", "ordering"]).add_prefix("sd_")
    summ = summ.join(ct.set_index("dataset")[["greedy_minus_ei", "batch10_minus_100_at100",
                                              "batch10_minus_100_at400"]])
    summ = summ.join(t1.reindex(columns=["greedy", "ei", "random"]).add_prefix("success_"))
    summ.to_csv(f"{args.out}/library_summary.csv")
    covs = ["size", "epistasis_rank", "local_optima_per_1e5", "navigability",
            "connected_fraction", "dynamic_range_iqr", "frac_multi_mutant",
            "n_positions_mutated", "budget_fraction_pct", "density_per_1e5"]
    cr = []
    for c in covs:
        for y in summ.columns:
            j = summ[[y]].join(cov[[c]]).dropna()
            if len(j) >= 6:
                rho, p = stats.spearmanr(j[c], j[y])
                cr.append(dict(covariate=c, outcome=y, rho=rho, p=p, n=len(j)))
    cr = pd.DataFrame(cr)
    cr.to_csv(f"{args.out}/covariate_correlations.csv", index=False)
    lt = summ.join(cov["library_type"]).groupby("library_type").mean(numeric_only=True)
    lines += ["## 5. Landscape covariates\n",
              "Strongest Spearman correlations (|rho| >= 0.5; n = libraries with the "
              "covariate; exploratory, no multiplicity control):\n",
              md(cr[cr["rho"].abs() >= 0.5].sort_values("p"), index=False),
              "", "Means by library type:\n", md(lt), ""]
    open(f"{args.out}/REPORT.md", "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
