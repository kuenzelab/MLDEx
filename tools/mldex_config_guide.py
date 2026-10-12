# MLDEx - Configuration guide derived from the MLDEx corpus
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Configuration guide derived from the MLDEx corpus.

Which representation x regressor is best, and how the answer moves with initial set size,
assay batch size, library size and regressor. Same population as `mldex_estimators.py`:
non-GP runs whose starting set holds no primary-endpoint target, success = primary target
reached within A acquired assays.

Every pooled number is library-balanced (mean of per-library means) so the 16 libraries
weigh equally, and every interval is a scenario-cluster bootstrap within library. "Tied with
best" means the paired bootstrap interval of (best - combo) includes zero; no multiplicity
correction, so the tied set is if anything too small.

Usage:
    python tools/mldex_config_guide.py --runs results/derived/mldex_runs.parquet \
        --covariates tables/landscape_covariates.csv --out results/derived/config_guide

Author: Raj
License: MIT
"""
import argparse
import os

import numpy as np
import pandas as pd

B = 400
RNG = np.random.default_rng(20260925)
SCEN = ["n_start", "n_gain", "seed"]

FAMILY = {
    "one_hot": "one-hot",
    **{f"blosum{k}": "substitution matrix" for k in (45, 50, 62, 80, 90)},
    "georgiev": "physicochemical", "kidera": "physicochemical", "physchem": "physicochemical",
    "esm2_t33_650M": "sequence PLM", "prot_t5": "sequence PLM", "prost_t5": "sequence PLM",
    "ankh_base": "sequence PLM", "esmc_600m": "sequence PLM",
    "saprot_650m": "structure-aware PLM", "prosst": "structure-aware PLM",
    "venus_rem": "structure-aware PLM",
    "esm_if1": "structure-based", "proteinmpnn_probs": "structure-based", "slae": "structure-based",
    "site:esm2_t33_650M": "PLM site/delta", "delta:esm2_t33_650M": "PLM site/delta",
    "site:prot_t5": "PLM site/delta", "delta:prot_t5": "PLM site/delta",
    "site:georgiev": "descriptor site/delta", "delta:georgiev": "descriptor site/delta",
    "site:slae": "structure site/delta", "delta:slae": "structure site/delta",
}
CHEAP = {"one-hot", "substitution matrix", "physicochemical"}
PLM = {"sequence PLM", "structure-aware PLM", "PLM site/delta"}


def md(df, index=True, digits=3):
    df = df.reset_index() if index else df
    fmt = lambda v: f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep] + body)


def balanced_boot(d, item_cols, endpoint):
    """Library-balanced mean of `endpoint` per item, with bootstrap draws (B x items)."""
    x = d.dropna(subset=[endpoint])
    items = x[item_cols].drop_duplicates().sort_values(item_cols).reset_index(drop=True)
    items["_i"] = np.arange(len(items))
    x = x.merge(items, on=item_cols)
    per_lib = []
    for _, xl in x.groupby("dataset"):
        key = xl.groupby(SCEN, sort=False).ngroup().to_numpy()
        S, I = key.max() + 1, len(items)
        s = np.zeros((S, I)); c = np.zeros((S, I))
        np.add.at(s, (key, xl["_i"].to_numpy()), xl[endpoint].to_numpy())
        np.add.at(c, (key, xl["_i"].to_numpy()), 1)
        W = RNG.multinomial(S, np.full(S, 1 / S), size=B).astype(float)
        W = np.vstack([np.ones(S), W])
        with np.errstate(invalid="ignore", divide="ignore"):
            per_lib.append((W @ s) / (W @ c))
    stack = np.stack(per_lib)            # libs x (B+1) x items
    bal = np.nanmean(stack, axis=0)       # (B+1) x items
    n_libs = np.isfinite(stack[:, 0, :]).sum(axis=0)
    return items.drop(columns="_i"), bal, n_libs


def summarise(items, bal, n_libs, name="success"):
    out = items.copy()
    out[name] = bal[0]
    out["lo"] = np.nanpercentile(bal[1:], 2.5, axis=0)
    out["hi"] = np.nanpercentile(bal[1:], 97.5, axis=0)
    out["n_libs"] = n_libs
    return out


def paired_gap(d, endpoint, group_a, group_b, by, pair):
    """Library-balanced paired gap mean(A) - mean(B) within `pair` cells, split by `by`."""
    x = d.dropna(subset=[endpoint]).copy()
    x["_g"] = np.where(x["family"].isin(group_a), "A",
                       np.where(x["family"].isin(group_b), "B", None))
    x = x[x["_g"].notna()]
    cell = x.groupby(pair + ["_g"])[endpoint].mean().unstack("_g").dropna()
    cell["gap"] = cell["A"] - cell["B"]
    cell = cell.reset_index()
    rows = []
    for lev, cl in cell.groupby(by) if by else [("all", cell)]:
        libs = []
        for _, c in cl.groupby("dataset"):
            key = c.groupby(SCEN, sort=False).ngroup().to_numpy()
            S = key.max() + 1
            s = np.bincount(key, c["gap"].to_numpy(), S); n = np.bincount(key, minlength=S)
            W = np.vstack([np.ones(S), RNG.multinomial(S, np.full(S, 1 / S), size=B)])
            libs.append((W @ s) / (W @ n))
        m = np.nanmean(np.stack(libs), axis=0)
        rows.append({**(dict(zip(by, lev if isinstance(lev, tuple) else (lev,))) if by else {}),
                     "gap": m[0], "lo": np.percentile(m[1:], 2.5),
                     "hi": np.percentile(m[1:], 97.5), "n_libs": len(libs)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--covariates", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--endpoint", default="prim_at_400")
    ap.add_argument("--acquisition", default="greedy")
    ap.add_argument("--include-esmc", action="store_true",
                    help="keep ESM-C. Excluded by default: its read-out layer was tuned per "
                         "library and no other model's was (preregistration section 3.4).")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    E = args.endpoint

    runs = pd.read_parquet(args.runs)
    runs = runs[runs["model"] != "gaussian_process"]
    cost = runs.groupby(["embedding", "model"])["wall_s"].mean().rename("cpu_h") / 3600
    d = runs[~runs["prim_at_start"] & (runs["acquisition"] == args.acquisition)].copy()
    if not args.include_esmc:
        d = d[d["embedding"] != "esmc_600m"]
    d["family"] = d["embedding"].map(FAMILY)
    assert d["family"].notna().all(), set(d.loc[d["family"].isna(), "embedding"])
    cov = pd.read_csv(args.covariates).set_index("library")
    size = cov["size"]
    d["library_size"] = pd.cut(d["dataset"].map(size), [0, 10_000, 100_000, np.inf],
                               labels=["<10k", "10k-100k", ">100k"])
    d["library_type"] = d["dataset"].map(cov["library_type"])
    L = [f"# MLDEx configuration guide (provisional)\n",
         f"Acquisition `{args.acquisition}`, endpoint `{E}` (primary target within the "
         f"assay budget), {len(d):,} runs, runs with a target in the starting set excluded. "
         "Library-balanced means, scenario-bootstrap 95% intervals.\n"]

    # A. every combination, with its tie to the best
    items, bal, nl = balanced_boot(d, ["embedding", "model"], E)
    combo = summarise(items, bal, nl)
    best = int(np.nanargmax(bal[0]))
    diff = bal[:, [best]] - bal
    combo["gap_to_best"] = diff[0]
    combo["tied_with_best"] = np.nanpercentile(diff[1:], 2.5, axis=0) <= 0
    combo = combo.join(cost, on=["embedding", "model"])
    combo["family"] = combo["embedding"].map(FAMILY)
    combo = combo.sort_values("success", ascending=False).reset_index(drop=True)
    combo.index += 1
    combo.to_csv(f"{args.out}/combinations.csv")
    tied = combo[combo["tied_with_best"]]
    cheapest = tied.sort_values("cpu_h").head(10)
    L += ["## A. Best representation x regressor\n",
          md(combo.head(25)[["embedding", "model", "family", "success", "lo", "hi",
                             "gap_to_best", "tied_with_best", "cpu_h"]]), "",
          f"**{len(tied)} of {len(combo)} combinations are statistically tied with the best.**"
          " Cheapest ten of the tied set:\n",
          md(cheapest[["embedding", "model", "family", "success", "cpu_h"]]), "",
          "Bottom 10:\n", md(combo.tail(10)[["embedding", "model", "success", "cpu_h"]]), ""]

    # A2. by library type and size class
    for grp in ("library_type", "library_size"):
        rows = []
        for lev, x in d.groupby(grp, observed=True):
            it, b, n = balanced_boot(x, ["embedding", "model"], E)
            s = summarise(it, b, n).sort_values("success", ascending=False).head(5)
            s.insert(0, grp, lev)
            rows.append(s)
        t = pd.concat(rows)
        t.to_csv(f"{args.out}/top_by_{grp}.csv", index=False)
        L += [f"### Top 5 combinations by {grp}\n",
              md(t[[grp, "embedding", "model", "success", "lo", "hi", "n_libs"]], index=False), ""]

    # B. family x regressor
    it, b, n = balanced_boot(d, ["family", "model"], E)
    fr = summarise(it, b, n).pivot(index="family", columns="model", values="success")
    fr["row_mean"] = fr.mean(axis=1)
    fr = fr.sort_values("row_mean", ascending=False)
    fr.loc["col_mean"] = fr.mean(axis=0)
    fr.to_csv(f"{args.out}/family_x_regressor.csv")
    L += ["## B. Representation family x regressor\n", md(fr), ""]

    # C/D. family x n_start, family x n_gain, and best regressor per family x n_start
    for fac in ("n_start", "n_gain"):
        it, b, n = balanced_boot(d, ["family", fac], E)
        t = summarise(it, b, n)
        w = t.pivot(index="family", columns=fac, values="success")
        nlib = t.groupby(fac)["n_libs"].max()
        w = w.loc[fr.index.drop("col_mean")]
        w.to_csv(f"{args.out}/family_x_{fac}.csv")
        L += [f"## {'C' if fac == 'n_start' else 'D'}. Family x {fac}\n",
              f"Libraries contributing per level: {nlib.to_dict()}\n", md(w), ""]
    it, b, n = balanced_boot(d, ["family", "model", "n_start"], E)
    t = summarise(it, b, n)
    rec = t.loc[t.groupby(["family", "n_start"])["success"].idxmax()]
    rec = rec.pivot(index="family", columns="n_start", values="model")
    rec.to_csv(f"{args.out}/best_regressor_by_family_nstart.csv")
    L += ["### Best regressor for each family at each initial set size\n", md(rec), ""]

    # E. PLM advantage over cheap encodings, paired within scenario x regressor
    pair = ["dataset", "n_start", "n_gain", "seed", "model"]
    L += ["## E. PLM advantage over cheap encodings (paired, pp of success)\n",
          "A = sequence / structure-aware PLM and PLM site/delta; B = one-hot, "
          "substitution matrix, physicochemical. Positive = PLM better.\n"]
    for by in (None, ["model"], ["n_start"], ["n_gain"], ["library_size"], ["library_type"],
               ["n_start", "n_gain"]):
        g = paired_gap(d, E, PLM, CHEAP, by, pair + ([] if not by else
                                                     [c for c in by if c not in pair]))
        name = "all" if not by else "_".join(by)
        g.to_csv(f"{args.out}/plm_gap_by_{name}.csv", index=False)
        if by == ["n_start", "n_gain"]:
            g = g.pivot(index="n_start", columns="n_gain", values="gap")
        L += [f"### by {name}\n", md(g, index=by == ["n_start", "n_gain"]), ""]
    g = paired_gap(d, E, {"PLM site/delta"}, {"sequence PLM"}, ["n_start"], pair)
    L += ["### Site/delta PLM minus mean-pooled PLM, by n_start\n", md(g, index=False), ""]

    open(f"{args.out}/REPORT.md", "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
