# MLDEx - Turn the final tables into LaTeX macros, so the manuscript has no hand-typed results
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Turn the final tables into LaTeX macros, so the manuscript has no hand-typed results.

Same contract as the four-library study's `12_inject_numbers.py`: every result quantity the
text quotes is a `\\newcommand` defined here and nowhere else, generated from
`results/derived/final/*.csv`. Design constants (40 cycles, the 0.95 threshold, the four
batch sizes) are protocol rather than results and are written out in the text.

Writes `manuscript/shared/numbers.tex` and `manuscript/shared/numbers.json`.

Usage:
    python tools/mldex_inject_numbers.py --in results/derived/final \
        --out manuscript/shared
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from mldex_macros import (EMBLABEL, LIBKEY, MODELKEY, MODLABEL,  # noqa: E402
                          Numbers, ROMAN, digits_to_words, fmt_p, fmt_p_rel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="results/derived/final")
    ap.add_argument("--out", default="manuscript/shared")
    a = ap.parse_args()
    D, N = a.inp, Numbers()
    os.makedirs(a.out, exist_ok=True)
    T = lambda f, **kw: pd.read_csv(os.path.join(D, f), **kw)

    # ---------------- population
    info = json.load(open(os.path.join(D, "final_info.json")))
    N.i("runsTotal", info["n_runs_total"])
    N.i("runsNonGP", info["n_runs_nonGP"])
    N.i("runsGP", info["n_runs_total"] - info["n_runs_nonGP"])
    N.i("runsEligible", info["n_runs_eligible"])
    N.i("runsGuided", info["n_runs_guided_eligible"])
    N["nLibraries"] = str(info["n_libraries"])
    # the training side of every leave-one-landscape-out statement
    N["nLibrariesMinusOne"] = str(info["n_libraries"] - 1)
    N.pp("startTargetPct", 1 - info["n_runs_eligible"] / info["n_runs_nonGP"])
    N.i("runsFail", info["n_numerical_failures_absent"])
    N.i("runsIncomplete", info["n_incomplete_absent"])
    N.i("runsDesigned", info["n_runs_designed"])
    N.num("failBoundPP", info["failure_bound_pp"], 4)
    N.i("covTests", info["n_covariate_tests"])
    N.num("covMinHolm", info["min_p_holm"], 2)
    N.num("densityRho", info["H2_density_vs_difficulty_rho"], 2)
    N.num("densityP", info["H2_density_vs_difficulty_p"], 2)

    lib = T("T0_libraries.csv", index_col=0)
    N.i("libMinVariants", lib["n_variants"].min())
    N.i("libMaxVariants", lib["n_variants"].max())
    N["libCombinatorial"] = str(int((lib["type"] == "combinatorial").sum()))
    N["libSubstitution"] = str(int((lib["type"] == "substitution").sum()))
    N.i("libMinTargets", lib["n_primary_targets"].min())
    N.i("libMaxTargets", lib["n_primary_targets"].max())
    N["libSecOneOrTwo"] = str(int((lib["n_secondary_targets"] <= 2).sum()))
    for l, r in lib.iterrows():
        k = LIBKEY.get(l, l)
        N.i(f"libN{k}", r["n_variants"])
        N.i(f"libTargets{k}", r["n_primary_targets"])
        N.pp(f"succGreedyFour{k}", r["greedy_A400"])
        N.pp(f"succGreedyOne{k}", r["greedy_A100"])
        N.pp(f"startPct{k}", r["start_has_target_pct"] / 100)
    sn = T("T0_start_target_by_nstart.csv", index_col=0)["start_has_target"]
    for n in (100, 1000):
        N.pp(f"startPctN{n}", sn.loc[n])

    # ---------------- H1 heterogeneity
    H = T("T2_heterogeneity_cr2.csv")
    main_spec = H[(H.endpoint == "prim_at_400") & (H.logit) & (~H.guided_only)]
    for _, r in main_spec.iterrows():
        k = r["factor"].replace("_", "")
        N.pp(f"isq{k}", r["i2_cr2"])
        N.pp(f"isq{k}Lo", r["i2_lo"])
        N.pp(f"isq{k}Hi", r["i2_hi"])
    mod = H[H.factor.isin(["representation", "regressor", "acquisition"])]
    N.pp("isqModellingMin", mod["i2_cr2"].min())
    N.pp("isqModellingLoMin", mod["i2_lo"].min())
    N["isqNspecs"] = str(int(H.groupby(["endpoint", "logit", "guided_only"]).ngroups))
    N["hetPmax"] = "%.0e" % H["p_cr2"].max()
    N["hetNtests"] = str(len(H))
    exp = H[H.factor.isin(["batch", "n_start"])]
    N.pp("isqExperMin", exp["i2_cr2"].min())
    N.pp("isqExperMax", exp["i2_cr2"].max())
    F = T("T2_gee_fit_diagnostics.csv")
    N.num("crTwoRatioMedian", F["median_cr2_over_cr0"].median(), 3)
    N.num("crTwoWorstLeverage", F["worst_leverage"].max(), 3)
    N["geeFitsUnstable"] = str(int((~F["converged_sane"]).sum()))

    # ---------------- factor ordering
    O = T("T1_ordering_summary.csv").set_index("endpoint")
    for ep, tag in (("prim_at_400", "Four"), ("prim_at_100", "One"), ("rmst400", "RMST")):
        r = O.loc[ep]
        N[f"ordDistinct{tag}"] = str(int(r["distinct_orderings"]))
        N.num(f"kendallW{tag}", r["kendall_w"], 2)
        for f in ("representation", "regressor", "acquisition", "batch", "n_start"):
            c = f"dominant_{f}"
            N[f"dom{tag}{f.replace('_', '')}"] = str(
                int(r[c]) if c in r.index and pd.notna(r[c]) else 0)

    # ---------------- transfer
    A = T("T3_between_library_agreement.csv")
    for ep, tag in (("prim_at_400", "Four"), ("prim_at_100", "One")):
        s = A[A.endpoint == ep].set_index("factor")
        for f in s.index:
            N.num(f"rho{tag}{f.replace('_', '')}", s.loc[f, "median_rho"], 2)
            N.pp(f"rhoNeg{tag}{f.replace('_', '')}", s.loc[f, "frac_negative"], 0)
    R = T("T3_within_library_reliability.csv")
    for ep, tag in (("prim_at_400", "Four"), ("prim_at_100", "One")):
        N.num(f"splitHalf{tag}", R[R.endpoint == ep]["seed_split_half_rho"].median(), 2)

    L = T("T4_lolo.csv")
    for ep, tag in (("prim_at_400", "Four"), ("prim_at_100", "One")):
        g = L[L.endpoint == ep]
        n = int(g["n_combos"].iloc[0])
        if "loloNcombos" not in N.v:
            N["loloNcombos"] = str(n)
        N.i(f"loloMedRank{tag}", g["held_out_rank"].median(), comma=False)
        N.i(f"loloMinRank{tag}", g["held_out_rank"].min(), comma=False)
        N.i(f"loloMaxRank{tag}", g["held_out_rank"].max(), comma=False)
        N[f"loloTopTenth{tag}"] = str(int((g["held_out_rank"] <= n / 10).sum()))
        N[f"loloBottomHalf{tag}"] = str(int((g["held_out_rank"] > n / 2).sum()))
        N[f"loloBeatsMedian{tag}"] = str(int((g["picked_success"] > g["median_combo"]).sum()))
        N.pp(f"loloPicked{tag}", g["picked_success"].mean())
        N.pp(f"loloMedianCombo{tag}", g["median_combo"].mean())
        N.pp(f"loloOracle{tag}", g["oracle"].mean())
        vc = g["picked"].value_counts()
        N[f"loloModalPick{tag}"] = EMBLABEL.get(vc.index[0].split("+")[0], "") + " + " + \
            MODLABEL.get(vc.index[0].split("+")[1], "")
        N[f"loloModalPickN{tag}"] = str(int(vc.iloc[0]))
        N[f"loloNdistinctPicks{tag}"] = str(int(g["picked"].nunique()))

    # ---------------- contrasts
    C = T("T5_contrasts.csv")

    def contrast(name, ep, tag):
        r = C[(C.contrast == name) & (C.endpoint == ep)].iloc[0]
        N.pp(f"{tag}", r["mean_diff"])
        N.pp(f"{tag}Lo", r["ci_lo"])
        N.pp(f"{tag}Hi", r["ci_hi"])
        N[f"{tag}Pos"] = str(int(r["libs_positive"]))
        N[f"{tag}Neg"] = str(int(r["libs_negative"]))
        N[f"{tag}Psf"] = fmt_p(r["p_signflip_exact"])
        N[f"{tag}Pwild"] = fmt_p(r["p_wild_cluster"])
        N[f"{tag}PsfRel"] = fmt_p_rel(r["p_signflip_exact"])
        N[f"{tag}PwildRel"] = fmt_p_rel(r["p_wild_cluster"])

    for A_, tag in ((100, "One"), (200, "Two"), (300, "Three"), (400, "Four")):
        contrast("batch 10 minus 100", f"prim_at_{A_}", f"batchA{tag}")
    contrast("greedy minus EI", "prim_at_400", "greedyEIFour")
    contrast("greedy minus EI", "prim_at_100", "greedyEIOne")
    contrast("batch 50 minus 100", "prim_at_400", "batchFiftyHundred")
    r = C[C.contrast.str.contains("greedy minus EI") & (C.endpoint == "rmst400")].iloc[0]
    N.num("greedyEIAssays", -r["mean_diff"], 1)
    N.num("greedyEIAssaysLo", -r["ci_hi"], 1)
    N.num("greedyEIAssaysHi", -r["ci_lo"], 1)
    N["greedyEIAssaysLibs"] = str(int(r["libs_negative"]))
    r = C[C.contrast.str.contains("batch 10 minus 100") & (C.endpoint == "rmst400")].iloc[0]
    N.num("batchAssays", -r["mean_diff"], 1)
    N.num("batchAssaysLo", -r["ci_hi"], 1)
    N.num("batchAssaysHi", -r["ci_lo"], 1)
    N["batchAssaysLibs"] = str(int(r["libs_negative"]))

    X = T("T5_crossover.csv").set_index("dataset")
    cx = X.drop(index="POOLED")["crossover_assays"].dropna()
    N.i("xoverPooled", X.loc["POOLED", "crossover_assays"], comma=False)
    N.i("xoverMin", cx.min(), comma=False)
    N.i("xoverMax", cx.max(), comma=False)
    N["xoverNlibs"] = str(len(cx))

    E = T("T5_early_stop.csv")
    for A_, tag in ((200, "Two"), (300, "Three"), (400, "Four")):
        s = E[E.budget == A_].set_index("n_gain")
        N.pp(f"stopTen{tag}", s.loc[10, "stopped_early_without_target"], 0)
        N.pp(f"stopTwenty{tag}", s.loc[20, "stopped_early_without_target"], 0)
        N.pp(f"stopHundred{tag}", s.loc[100, "stopped_early_without_target"], 0)
    P = T("T5_pitfall_resource.csv")
    N.num("spanAsTerminated", P.iloc[0]["mean_batch_span_pp"], 1)
    N.num("spanMatched", P.iloc[1]["mean_batch_span_pp"], 1)
    N.num("spanRatio", P.iloc[0]["mean_batch_span_pp"] / P.iloc[1]["mean_batch_span_pp"], 1)

    # ---------------- combinations and cost
    for A_, tag in ((400, "Four"), (100, "One")):
        c = T(f"config_A{A_}/combinations.csv", index_col=0)
        tie = c[c["tied_with_best"]]
        N[f"tied{tag}"] = str(int(len(tie)))
        N[f"nCombos{tag}"] = str(int(len(c)))
        N.num(f"tieCostRatio{tag}", tie["cpu_h"].max() / tie["cpu_h"].min(), 0)
        N.num(f"tieCostMin{tag}", tie["cpu_h"].min(), 3)
        N.num(f"tieCostMax{tag}", tie["cpu_h"].max(), 1)
        for i in range(3):
            r = c.iloc[i]
            N.combo(f"best{tag}{ROMAN[i + 1]}", r["embedding"], r["model"])
            N.pp(f"best{tag}{ROMAN[i + 1]}Succ", r["success"])
            N.num(f"best{tag}{ROMAN[i + 1]}Cost", r["cpu_h"], 3)
        ch = tie.sort_values("cpu_h").iloc[0]
        N.combo(f"cheapTied{tag}", ch["embedding"], ch["model"])
        N.pp(f"cheapTied{tag}Succ", ch["success"])
        N.num(f"cheapTied{tag}Cost", ch["cpu_h"], 3)
        # regressor marginals
        m = T(f"E2_combo_by_library_prim_at_{A_}.csv", index_col=0)
        reg = m.groupby(m.index.str.split("+").str[1]).mean()
        mu = reg.mean(axis=1).sort_values(ascending=False)
        N[f"bestRegressor{tag}"] = MODLABEL[mu.index[0]]
        N.pp(f"bestRegressor{tag}Succ", mu.iloc[0])
        N.pp(f"mlp{tag}Succ", mu.loc["mlp"])
        N[f"mlpLast{tag}"] = str(int((reg.rank(ascending=False).loc["mlp"] == len(reg)).sum()))

    # ---------------- PLM gap
    for A_, tag in ((400, "Four"), (100, "One")):
        g = T(f"config_A{A_}/plm_gap_by_all.csv").iloc[0]
        N.pp(f"plmGap{tag}", g["gap"])
        N.pp(f"plmGap{tag}Lo", g["lo"])
        N.pp(f"plmGap{tag}Hi", g["hi"])
        s = T(f"config_A{A_}/plm_gap_by_n_start.csv").set_index("n_start")
        for n in (100, 200, 500, 1000):
            N.pp(f"plmGap{tag}N{n}", s.loc[n, "gap"])
            N.pp(f"plmGap{tag}N{n}Lo", s.loc[n, "lo"])
            N.pp(f"plmGap{tag}N{n}Hi", s.loc[n, "hi"])
        m = T(f"config_A{A_}/plm_gap_by_model.csv").set_index("model")
        for mo in m.index:
            N.pp(f"plmGap{tag}{MODELKEY[mo]}", m.loc[mo, "gap"])
            N.pp(f"plmGap{tag}{MODELKEY[mo]}Lo", m.loc[mo, "lo"])
            N.pp(f"plmGap{tag}{MODELKEY[mo]}Hi", m.loc[mo, "hi"])
    S = T("T6_plm_gap_by_library_signs.csv", dtype={"level": str})
    for ep, tag in (("prim_at_400", "Four"), ("prim_at_100", "One")):
        s = S[(S.endpoint == ep) & (S.by == "n_start")].set_index("level")
        for n in (100, 1000):
            N[f"plmLibs{tag}N{n}"] = str(int(s.loc[str(n), "libs_plm_better"]))
            N[f"plmLibsTot{tag}N{n}"] = str(int(s.loc[str(n), "n_libs"]))
            N.num(f"plmSignP{tag}N{n}", s.loc[str(n), "p_signflip"], 3)
        m = S[(S.endpoint == ep) & (S.by == "model")].set_index("level")
        for mo in ("lightgbm", "ridge"):
            N[f"plmLibs{tag}{MODELKEY[mo]}"] = str(int(m.loc[mo, "libs_plm_better"]))
            N.num(f"plmSignP{tag}{MODELKEY[mo]}", m.loc[mo, "p_signflip"], 4)
    B = T("E1b_site_gap_per_library.csv")
    for ep, tag in (("prim_at_400", "Four"), ("prim_at_100", "One")):
        s = B[B.endpoint == ep].groupby("n_start")["gap"].mean()
        for n in (100, 1000):
            N.pp(f"siteGap{tag}N{n}", s.loc[n])

    # ---------------- positive results: guidance premium, selection, recovery
    pi = json.load(open(os.path.join(D, "positive_info.json")))
    N.num("densityPerThousand", 1000 * pi["target_density_mean"], 2)
    for A, tag in ((100, "One"), (200, "Two"), (400, "Four")):
        N.pp(f"guidedGreedy{tag}", pi[f"greedy_at_{A}"])
        N.pp(f"guidedRandom{tag}", pi[f"random_at_{A}"])
        N.num(f"guidedFold{tag}", pi[f"fold_at_{A}"], 1)
    N.i("randomBudgetMatch", pi["random_budget_matching_greedy100"], comma=False)
    N.num("assaySaving", pi["assay_saving_fold"], 1)
    N.i("greedyBudgetFifty", pi["greedy_budget_50"], comma=False)
    N.i("randomBudgetFifty", pi["random_budget_50"], comma=False)
    N["guidanceLibsWin"] = str(int(pi["guidance_libs_greedy_beats_random"]))
    N.num("guidanceFoldMedian", pi["guidance_fold_median"], 1)
    N.num("guidanceFoldMin", pi["guidance_fold_min"], 1)
    N.num("guidanceFoldMax", pi["guidance_fold_max"], 1)
    for A, tag in ((100, "One"), (400, "Four")):
        e, m = pi[f"freq_pick_{A}"].split("+")
        N.combo(f"freqPick{tag}", e, m)
        N.num(f"freqPick{tag}Cost", pi[f"freq_pick_{A}_cost"], 3)
        N.pp(f"freqPick{tag}Succ", pi[f"freq_pick_{A}_success"])
        N.i(f"freqPick{tag}Rank", pi[f"freq_pick_{A}_rank_median"], comma=False)
        N.pp(f"oracle{tag}", pi[f"oracle_{A}"])
        N.pp(f"medianCombo{tag}", pi[f"median_combo_{A}"])
    SS = T("P2_selection_strategies.csv")
    SMAP = {"highest mean success": "Leader", "best worst case": "Maximin",
            "best mean rank": "MeanRank", "most often in top decile": "Freq",
            "most often in top decile, cheap only": "FreqCheap"}
    for _, r in SS.iterrows():
        tag = {100: "One", 400: "Four"}[int(r["budget"])] + SMAP[r["strategy"]]
        N.i(f"sel{tag}Rank", r["median_rank"], comma=False)
        N[f"sel{tag}Top"] = str(int(r["top_decile"]))
        N.pp(f"sel{tag}Succ", r["mean_success"])
        N.pp(f"sel{tag}Recovery", r["recovery"], 0)
        N[f"sel{tag}Npicks"] = str(int(r["n_distinct_picks"]))

    # ---------------- recommendations and batch
    BB = T("E5_best_batch_by_budget.csv").set_index("budget")
    for A_, tag in ((100, "One"), (400, "Four")):
        N[f"bestBatch{tag}"] = str(int(BB.loc[A_, "best"]))
    N.write(a.out)


if __name__ == "__main__":
    main()
