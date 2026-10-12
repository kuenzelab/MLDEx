# MLDEx - Audit the benchmark against the claims the manuscript makes about it
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Audit the benchmark against the claims the manuscript makes about it.

Phase A of the JCIM plan: establish what was actually run before deciding what to run next.
Checks the run log for completeness, reproduces the campaign counts and exclusions, confirms
the unit of analysis, and recomputes each headline estimate from the saved data rather than
reading it out of the manuscript.

Writes results/derived/final/AUDIT_*.csv and prints a summary table.

Usage:
    python tools/mldex_audit.py --runs results/derived/mldex_runs.parquet

Author: Raj
License: MIT
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

MODELS_ANALYSED = ["linear", "ridge", "elastic_net", "svr", "rf", "lightgbm", "xgboost", "mlp"]
DESIGNED = 557_171          # non-GP grid size, config/campaign_mldex16_nongp.json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/derived/mldex_runs.parquet")
    ap.add_argument("--out", default="results/derived/final")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    r = pd.read_parquet(a.runs)
    rep = {}

    # ---- completeness
    rep["rows_in_log"] = len(r)
    rep["designed_non_gp"] = DESIGNED
    rep["absent_from_log"] = DESIGNED - len(r)
    rep["duplicate_run_ids"] = int(r["run_id"].duplicated().sum())
    rep["landscapes"] = int(r["dataset"].nunique())
    rep["representations"] = int(r["embedding"].nunique())
    rep["models_in_log"] = int(r["model"].nunique())
    rep["acquisitions"] = sorted(r["acquisition"].unique())
    rep["n_start_levels"] = sorted(int(x) for x in r["n_start"].unique())
    rep["n_gain_levels"] = sorted(int(x) for x in r["n_gain"].unique())
    rep["seeds"] = sorted(int(x) for x in r["seed"].unique())
    rep["terminal_status"] = {k: int(v) for k, v in r["final_status"].value_counts().items()}
    rep["runs_without_outcome"] = int(r["final_status"].isna().sum())

    # ---- the two analysed populations
    gp = r[r["model"] == "gaussian_process"]
    ng = r[r["model"] != "gaussian_process"]
    rep["gaussian_process_runs_excluded"] = len(gp)
    rep["non_gp_runs"] = len(ng)
    rep["excluded_initial_set_held_target"] = int(ng["prim_at_start"].sum())
    rep["analysed_configuration_comparisons"] = int((~ng["prim_at_start"]).sum())
    rep["guided_eligible"] = int(((~ng["prim_at_start"]) & (ng["acquisition"] != "random")).sum())

    # ---- is any cell systematically missing?
    cells = (ng.groupby(["dataset", "embedding", "model"]).size()
             .rename("n").reset_index())
    full = cells["n"].max()
    thin = cells[cells["n"] < full]
    thin.to_csv(f"{a.out}/AUDIT_thin_cells.csv", index=False)
    rep["cells_total"] = len(cells)
    rep["cells_below_full"] = len(thin)
    rep["cells_empty"] = int((ng.groupby(["dataset", "embedding", "model"]).size()
                              .reindex(pd.MultiIndex.from_product(
                                  [ng["dataset"].unique(), ng["embedding"].unique(),
                                   ng["model"].unique()],
                                  names=["dataset", "embedding", "model"]))
                              .isna().sum()))
    if len(thin):
        worst = thin.sort_values("n").head(5)
        rep["thinnest_cells"] = worst.to_dict("records")

    # ---- unit of analysis: campaigns are not independent landscapes
    rep["campaigns_per_landscape_median"] = int(ng.groupby("dataset").size().median())
    rep["scenarios"] = int(ng.groupby(["dataset", "n_start", "n_gain", "seed"]).ngroups)
    rep["independent_landscapes"] = int(ng["dataset"].nunique())

    # ---- headline estimates, recomputed with a landscape bootstrap
    el = ng[~ng["prim_at_start"]]
    # the manuscript's configuration contrasts are computed on the guided arms only; the
    # random arm is a comparator, not a configuration, and including it dilutes the contrast
    guided = el[el["acquisition"] != "random"]
    rng = np.random.default_rng(11)

    def landscape_ci(per_lib, n=4000):
        v = np.asarray(per_lib, float)
        v = v[~np.isnan(v)]
        if len(v) < 2:
            return np.nan, np.nan, np.nan, 0
        bs = [np.mean(rng.choice(v, len(v), replace=True)) for _ in range(n)]
        return v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(v)

    def paired_by_landscape(d, col, hi, lo, ep, pair_keys):
        """Per-landscape mean of (hi - lo) over matched cells, as the manuscript pairs them."""
        x = d.dropna(subset=[ep])
        x = x[x[col].isin([hi, lo])]
        piv = x.pivot_table(index=pair_keys, columns=col, values=ep, aggfunc="mean")
        if hi not in piv or lo not in piv:
            return pd.Series(dtype=float)
        piv = piv.dropna(subset=[hi, lo])
        diff = (piv[hi] - piv[lo]).reset_index()
        return diff.groupby("dataset")[0].mean()

    pair_batch = ["dataset", "n_start", "seed", "embedding", "model", "acquisition"]
    pair_acq = ["dataset", "n_start", "n_gain", "seed", "embedding", "model"]
    rows = []

    def add(name, per_lib, manuscript, note=""):
        m, lo, hi, k = landscape_ci(per_lib)
        pos = int((per_lib > 0).sum()) if len(per_lib) else 0
        rows.append(dict(finding=name, estimate_pp=100 * m, ci_lo_pp=100 * lo,
                         ci_hi_pp=100 * hi, landscapes_favouring=f"{pos}/{k}",
                         manuscript_pp=manuscript, note=note))

    add("greedy minus expected improvement, 400 assays",
        paired_by_landscape(guided, "acquisition", "greedy", "ei", "prim_at_400", pair_acq),
        6.3, "landscape bootstrap; manuscript uses a scenario-cluster bootstrap")
    add("greedy minus expected improvement, 100 assays",
        paired_by_landscape(guided, "acquisition", "greedy", "ei", "prim_at_100", pair_acq),
        6.2, "")
    add("batch 10 minus batch 100, 100 assays",
        paired_by_landscape(guided, "n_gain", 10, 100, "prim_at_100", pair_batch),
        8.1, "")
    add("batch 10 minus batch 100, 400 assays",
        paired_by_landscape(guided, "n_gain", 10, 100, "prim_at_400", pair_batch),
        -16.9, "within the main corpus this contrast is confounded with the stopping rule; "
               "the patience-free arm resolves it")
    add("MLP minus XGBoost, 400 assays",
        (guided[guided["model"] == "mlp"].groupby("dataset")["prim_at_400"].mean()
         - guided[guided["model"] == "xgboost"].groupby("dataset")["prim_at_400"].mean()),
        None, "marginal, not paired")

    A = pd.DataFrame(rows)
    A.to_csv(f"{a.out}/AUDIT_headline_estimates.csv", index=False)

    with open(f"{a.out}/AUDIT_report.json", "w") as fh:
        json.dump(rep, fh, indent=2, default=str)

    print("== completeness")
    for k in ("designed_non_gp", "rows_in_log", "absent_from_log", "duplicate_run_ids",
              "runs_without_outcome", "landscapes", "representations", "models_in_log"):
        print(f"   {k:42s} {rep[k]}")
    print(f"   {'terminal statuses':42s} {rep['terminal_status']}")
    print("== analysed populations")
    for k in ("gaussian_process_runs_excluded", "non_gp_runs",
              "excluded_initial_set_held_target", "analysed_configuration_comparisons"):
        print(f"   {k:42s} {rep[k]:,}")
    print("== design coverage")
    for k in ("cells_total", "cells_below_full", "cells_empty"):
        print(f"   {k:42s} {rep[k]}")
    print("== unit of analysis")
    for k in ("independent_landscapes", "scenarios", "campaigns_per_landscape_median"):
        print(f"   {k:42s} {rep[k]:,}")
    print("== headline estimates, recomputed from the run log (landscape bootstrap)")
    print(A.round(2).to_string(index=False))
    chk = A.dropna(subset=["manuscript_pp"])
    bad = chk[(chk["manuscript_pp"] < chk["ci_lo_pp"]) | (chk["manuscript_pp"] > chk["ci_hi_pp"])]
    print(f"\n   manuscript values inside the landscape-bootstrap interval: "
          f"{len(chk) - len(bad)}/{len(chk)}")
    if len(bad):
        print(bad[["finding", "manuscript_pp", "ci_lo_pp", "ci_hi_pp"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
