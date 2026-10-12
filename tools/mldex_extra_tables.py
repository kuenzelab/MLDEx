# MLDEx - Supporting tables for the MLDEx figures (per-library detail the main tables omit)
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Supporting tables for the MLDEx figures (per-library detail the main tables omit).

Runs in the same environment as ``mldex_final_tables.py`` and reads the same run-level
parquet, so that the plotting script can stay free of parquet/statsmodels dependencies.

Outputs, all in ``results/derived/final/``
    E1_plm_gap_per_library.csv     PLM minus cheap, per library, by n_start and by regressor
    E2_combo_by_library_<ep>.csv   success of every combination in every library (greedy)
    E3_start_contamination.csv     share of runs whose starting set already holds a target,
                                   per library and n_start, with the analytic expectation
    E4_recommendations.csv         top combinations per (n_start, assay budget), overall and
                                   among cheap (<= 0.05 CPU-h/run) combinations
    E5_best_batch_by_budget.csv    library-balanced best batch size at each assay budget
    E6_family_by_library.csv       success of every representation family in every library

Author: Raj
License: MIT
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mldex_final_tables import load  # noqa: E402
from mldex_config_guide import FAMILY, CHEAP, PLM, balanced_boot, summarise  # noqa: E402

CHEAP_CPU_H = 0.05


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = a.out
    os.makedirs(out, exist_ok=True)

    runs, _ = load(a.runs)
    el = runs[~runs["prim_at_start"]].copy()
    # ESM-C is excluded from every comparison of combinations (preregistration section 3.4)
    g1 = el[(el["acquisition"] == "greedy") & (el["embedding"] != "esmc_600m")].copy()
    cost = runs.groupby(["embedding", "model"])["wall_s"].mean().rename("cpu_h") / 3600

    # E1 PLM gap per library
    x = g1[g1["family"].isin(PLM | CHEAP)].copy()
    x["grp"] = np.where(x["family"].isin(PLM), "P", "C")
    rows = []
    for ep in ("prim_at_100", "prim_at_400"):
        c = x.dropna(subset=[ep]).groupby(
            ["dataset", "n_start", "n_gain", "seed", "model", "grp"])[ep].mean().unstack("grp").dropna()
        c["gap"] = c["P"] - c["C"]
        c = c.reset_index()
        for by in ("n_start", "model", "n_gain"):
            t = c.groupby(["dataset", by])["gap"].mean().reset_index()
            t.insert(0, "endpoint", ep)
            t.insert(1, "by", by)
            rows.append(t.rename(columns={by: "level"}))
    pd.concat(rows).to_csv(f"{out}/E1_plm_gap_per_library.csv", index=False)

    # site/delta vs mean-pooled PLM, per library by n_start
    y = g1[g1["family"].isin({"PLM site/delta", "sequence PLM"})].copy()
    y["grp"] = np.where(y["family"] == "PLM site/delta", "S", "M")
    rows = []
    for ep in ("prim_at_100", "prim_at_400"):
        c = y.dropna(subset=[ep]).groupby(
            ["dataset", "n_start", "n_gain", "seed", "model", "grp"])[ep].mean().unstack("grp").dropna()
        c["gap"] = c["S"] - c["M"]
        t = c.reset_index().groupby(["dataset", "n_start"])["gap"].mean().reset_index()
        t.insert(0, "endpoint", ep)
        rows.append(t)
    pd.concat(rows).to_csv(f"{out}/E1b_site_gap_per_library.csv", index=False)

    # E2 combination x library
    g1c = g1.copy()
    g1c["combo"] = g1c["embedding"] + "+" + g1c["model"]
    for ep in ("prim_at_100", "prim_at_400"):
        g1c.groupby(["combo", "dataset"])[ep].mean().unstack().to_csv(
            f"{out}/E2_combo_by_library_{ep}.csv")

    # E3 starting-set contamination
    t = runs.groupby(["dataset", "n_start"])["prim_at_start"].mean().reset_index()
    t["analytic_expectation"] = 1 - 0.999 ** t["n_start"]
    t.to_csv(f"{out}/E3_start_contamination.csv", index=False)

    # E4 recommendations
    rec = []
    for ep in ("prim_at_100", "prim_at_400"):
        for ns in (100, 200, 500, 1000):
            d = g1[g1["n_start"] == ns]
            it, bal, nl = balanced_boot(d, ["embedding", "model"], ep)
            s = summarise(it, bal, nl).join(cost, on=["embedding", "model"])
            s["family"] = s["embedding"].map(FAMILY)
            s = s[s["n_libs"] >= 10]
            for label, sub in (("overall", s), ("cheap", s[s["cpu_h"] <= CHEAP_CPU_H])):
                top = sub.sort_values("success", ascending=False).head(3).copy()
                top.insert(0, "pool", label)
                top.insert(0, "n_start", ns)
                top.insert(0, "endpoint", ep)
                top["rank"] = range(1, len(top) + 1)
                rec.append(top)
    pd.concat(rec).to_csv(f"{out}/E4_recommendations.csv", index=False)

    # The same table with ESM-C kept in. ESM-C is excluded everywhere else because its
    # read-out layer was tuned per landscape and no other representation's was, so its
    # success is not comparable; this variant exists only for the configuration guide, whose
    # caption states the caveat.
    g1e = el[el["acquisition"] == "greedy"].copy()
    rec_e = []
    for ep in ("prim_at_100", "prim_at_400"):
        for ns in (100, 200, 500, 1000):
            d = g1e[g1e["n_start"] == ns]
            it, bal, nl = balanced_boot(d, ["embedding", "model"], ep)
            s_ = summarise(it, bal, nl).join(cost, on=["embedding", "model"])
            s_["family"] = s_["embedding"].map(FAMILY)
            s_ = s_[s_["n_libs"] >= 10]
            for label, sub in (("overall", s_), ("cheap", s_[s_["cpu_h"] <= CHEAP_CPU_H])):
                top = sub.sort_values("success", ascending=False).head(3).copy()
                top.insert(0, "pool", label)
                top.insert(0, "n_start", ns)
                top.insert(0, "endpoint", ep)
                top["rank"] = range(1, len(top) + 1)
                rec_e.append(top)
    pd.concat(rec_e).to_csv(f"{out}/E4_recommendations_with_esmc.csv", index=False)

    # E5 best batch at each budget, library-balanced
    rows = []
    gd = el[el["acquisition"] != "random"]
    for A in (100, 200, 300, 400):
        ep = f"prim_at_{A}"
        t = gd.dropna(subset=[ep]).groupby(["dataset", "n_gain"])[ep].mean().unstack()
        t = t.dropna(axis=1, how="any")
        m = t.mean()
        rows.append(dict(budget=A, **{f"batch_{k}": v for k, v in m.items()},
                         best=int(m.idxmax()), libs_best=t.idxmax(axis=1).value_counts().to_dict()))
    pd.DataFrame(rows).to_csv(f"{out}/E5_best_batch_by_budget.csv", index=False)

    # E6 family x library
    g1["family"] = g1["embedding"].map(FAMILY)
    for ep in ("prim_at_100", "prim_at_400"):
        g1.groupby(["family", "dataset"])[ep].mean().unstack().to_csv(
            f"{out}/E6_family_by_library_{ep}.csv")
    # E7 early stopping by batch size: the plateau rule is ten idle CYCLES, i.e. 100 assays of
    # patience at batch 10 but 1,000 at batch 100, so a budget comparison beyond the first
    # 100 assays mixes batch size with patience. Libraries whose primary threshold exceeds
    # 0.95 of the maximum (GFP, STAB2) are excluded: their runs stop on the secondary target.
    es = el[(el["acquisition"] != "random") & (el["thr_prim"] <= 0.95)].copy()
    es["spent"] = es["n_cycles_used"] * es["n_gain"]
    rows = []
    for A in (100, 200, 300, 400):
        for ng in (10, 20, 50, 100):
            if 40 * ng < A:
                continue
            x = es[es["n_gain"] == ng]
            hit = x["first_acq"] <= A
            rows.append(dict(budget=A, n_gain=ng, reached=hit.mean(),
                             stopped_early_without_target=((~hit) & (x["spent"] < A)
                                                           & (x["final_status"] != "max_cycles")).mean(),
                             still_running_unreached=((~hit) & (x["spent"] >= A)).mean(),
                             n=len(x)))
    pd.DataFrame(rows).to_csv(f"{out}/T5_early_stop.csv", index=False)
    print("extra tables written")


if __name__ == "__main__":
    main()
