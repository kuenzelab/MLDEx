#!/usr/bin/env python3
# MLDEx - Injection layer: numbers.json -> manuscript/paper/numbers.tex
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Injection layer: numbers.json -> manuscript/paper/numbers.tex

Every quantity the manuscript reports is emitted here as a LaTeX macro. The .tex sources
contain no numeric literals for results; they contain \\Nfoo macros. This is the mechanism
that makes "no hand-typed literals" checkable rather than aspirational.

Also resolves the estimator provenance for the span table. Two pooled EB spans were in
circulation:

  block.span_{repr,regr}_eb   0.5375 / 0.9169
      point estimate of the EB-shrunken span, computed from the canonical GEE stored in
      headline_model_coefficients.csv (fitted once, in 02_statistics.py).

  gate23_spans_by_library.csv 0.588 / 1.006
      median of the bootstrap draws of the same functional, computed from a model refitted
      inside 11_stratified.py.

They differ for two reasons: a different fit, and a median-of-draws rather than a point
estimate (the span is convex in the coefficient noise, so the median of draws sits above
the point estimate). The per-library spans exist only in the second source. A table that
compares pooled with per-library must use one fit and one estimator on every cell, so the
CSV is canonical for the span table and the point estimates are retained as a sensitivity.
Both are emitted; the manuscript uses the CSV values and says which estimator it is.

Notes:
    - F.3: quantities derived from three seeds and a median bootstrap SE do not support
      four
    - significant figures. These are rounded where they are emitted rather than in the
      source
    - tables, so the CSVs keep full precision and only the printed value is honest about
      it.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

T = S.TABLES
OUT = S.ROOT / "manuscript" / "paper" / "numbers.tex"
OUT_SI = S.ROOT / "manuscript" / "supplementary" / "numbers.tex"
OUT_PRE = S.ROOT / "manuscript" / "preprint" / "numbers.tex"


def add(d: dict, key: str, val) -> None:
    d[key] = val


LIBTAG = {"GFP": "GFP", "PHOT": "PHOT", "RASK": "RASK", "YAP1": "YAPone"}


def collect() -> dict:
    """collect.
    
    Notes:
        - ---- power
          ----------------------------------------------------------------------
        - the GEE groups on (library, n_start, n_gain); the bootstrap clusters
          additionally
        - split by seed, so the two counts differ by a factor of the seed count.
        - sensitivity: point estimates from the canonical GEE
        - every contrast in which n_gain = 10 is one side, across all four n_start
          strata
        - scenario-cluster bootstrap interval for the leading combination. Its 192 runs
          are
        - one per (library, n_start, n_gain, seed) cell, so they are clustered, not
          independent
        - draws; a Wilson interval on them would understate the uncertainty.
        - The claim in the text is about the fifteen statistically inseparable
          combinations, so
        - the spread has to be taken over exactly those, not between two frontier
          points.
        - Target counts before and after the stability filter. All campaigns run on the
          filtered
        - library, so the post-filter count is the one every per-library result
          conditions on;
        - the pre-filter count is a property of the DMS assay. Quoting one where the
          other is
        - meant is what put 80 and 78 in circulation for the same library.
        - is the filtered one; the recompute on filtered libraries needs a GPU and was
          not run,
        - so the population is stated wherever these are quoted). YAP1 has no cached
        - Probability that a uniformly random ranking also puts zero targets in its top
          1 %.
        - Closed form for the design, not a new measurement: hypergeometric, t targets
          among
        - N variants, top-k slice. Reported because with two targets the observation
          carries
        - almost no information, and saying so is the difference between a finding and
          an
        - ---- seed-to-seed spread of the combination ranking
          -------------------------------
        - Where the censored runs sit. Table S8 reports censoring per combination and
          the main
        - text reports it per library; without both a reader cannot tell that the
          censored runs
        - every run including n_start = 3000, which adds 24 scenarios (2 libraries x 4
          batch
        - sizes x 3 seeds) and gives 216 / 44,373 / 96.3 %. The manuscript's population
          is the
        - balanced block, where the same quantities are 192 / 41,470 / 95.8 %. The
          effective
        - replication of a degenerate arm IS its cluster count, so this must track the
          block.
        - ---- DDG coverage and seed-pool composition (19_ddg_coverage.py)
          ------------------
        - The filter statistics above (\\Nremoved*, \\Nddg*) describe what the filter
          did to the
        - variants it was defined on. These describe how many variants it was defined on
          at
        - all, which is the quantity that determines what "the library was filtered"
          means.
        - fmt() gives three decimals below 1, which reads as false precision on a
          percentage;
        - the sub-1% coverage figures are emitted at two significant figures as strings
        - the order-statistic null: how far the observed starting quality sits from a
          pure
        - draw. Reported separately for YAP1, whose pool is the one the tie-break moves.
        - ---- B.1: the stopping rule as a confound (21_assay_accounting.py)
          ---------------
        - Two starting-set gaps exist and are not the same quantity: the gap the
          campaigns
        - actually began from, and the gap an unbiased draw from the seed pool would be
          expected
        - to give. Both are needed -- the second is what makes the first sampling rather
          than
        - modelling -- so both are emitted, with "Obs" or "Exp" in the name. Quoting one
          under a
        - bare name put 0.5, 1.0, 0.53-2.93 and 1.0-3.6 in circulation for GFP.
        - ---- per-family resolution for the within-library batch contrast (B.4.1)
          ---------
        - ---- B.2 heterogeneity, B.3.1 collapsible scale (23_interaction_and_scale.py)
          ----
        - NhetIsqMin/Max/Pmax are deliberately absent. They were the uncorrected I^2
          range and
        - the uncorrected worst p-value; both are superseded by the CR2 figures below,
          and a
        - single range across five factors misreports both of its ends once corrected.
        - Q and df come from the CR2 fit, not the uncorrected one: the manuscript quotes
          them
        - beside the CR2 p-values and I-squared, and mixing the two denominators in one
          sentence
        - ---- B.2.2/B.2.3 rank vectors with scenario-bootstrap probabilities
          -------------
        - ">" is not printable in OT1 text mode -- it renders as an inverted question
        - mark. The CSVs keep the plain separator; only the LaTeX macro is escaped.
        - How much the level-count correction shrinks the contrast. Taken from the CSV,
          not
        - from the summary JSON: the JSON stores the two values already rounded to three
        - decimals, and dividing those gives 12.5 on RASK where the full-precision ratio
          is
        - risk-difference dispersion (level-count corrected), from 23_
        - the uncorrected span on the same scale, so the SI caption can contrast the two
        - ---- B.4.1/B.4.2 resolution bound per comparison family
          --------------------------
        - ---- B.5.1 endpoint robustness, B.6.1 library-level covariates
          ------------------
        - ---- Fig 2b: how many of the per-regressor differences actually resolve
          ----------
        - ---- H2 target density, per 100,000 variants
          -------------------------------------
        - ---- C5 seed-exclusion bias direction (41_seed_exclusion_bias.py)
          ---------------
        - ---- C8 study-wide multiplicity (39_study_multiplicity.py)
          ----------------------
        - ---- C4 variance-decomposition scale check (37_variance_scale.py)
          ---------------
        - ---- level-count bias of the correction itself (33_shrinkage_bias.py)
          -----------
        - expressed as a percentage of the common dispersion, which is what makes the
          two
        - how much of RASK's observed contrast the residual bias could account for
        - ---- CR2-corrected heterogeneity (32_cr2_heterogeneity.py)
          ----------------------
        - values transcribed from the benchmark release, not derived here, so they live
          under
        - Data/ with their source URL and access date rather than in results/tables,
          which a
        - multi-mutant subset alone (98.7%). Pairing 165,407 with 99.8% is wrong.
        - C.3 complete-case bound
        - and all-negative sign assignments reach the observed mean, so it is a property
          of
        - the cluster count and is derived here rather than stored.
        - ---- revision arms; present only once the campaigns have been merged
          -------------
        - The YAP1 greedy contrast is negative and the sentence reads "loses X
          percentage
        - points", so the macro carries the magnitude and the sign lives in the prose.
    """
    n = json.loads((S.ROOT / "results" / "numbers.json").read_text())
    b = {k[len("block."):]: v for k, v in n.items() if k.startswith("block.")}
    f = {k[len("full."):]: v for k, v in n.items() if k.startswith("full.")}
    d: dict = {}

    add(d, "NrunsDesigned", b["n_runs_designed"])
    add(d, "NrunsLost", b["n_runs_designed"] - b["n_runs"])
    add(d, "Nruns", b["n_runs"])
    add(d, "Ncycles", b["n_cycle_rows"])
    add(d, "NcyclesRaw", f["qc_n_cycle_rows_raw"])
    add(d, "NcpuHours", b["total_cpu_hours"])
    add(d, "NsuccessOverall", 100 * b["success_ratio_all_acquisitions"])
    add(d, "NsuccessGreedy", 100 * b["success_greedy"])
    add(d, "NsuccessEI", 100 * b["success_ei"])
    add(d, "NsuccessRandom", 100 * b["success_random"])
    for ds in S.DATASETS:
        add(d, f"Nsuccess{LIBTAG[ds]}", 100 * b[f"success_{ds}"])
        add(d, f"Nlib{LIBTAG[ds]}", b[f"library_size_{ds}"])
    add(d, "NsuccessPHOTei", 100 * b["success_PHOT_ei"])
    add(d, "NsuccessPHOTgreedy", 100 * b["success_PHOT_greedy"])
    add(d, "NsuccessPHOTrandom", 100 * b["success_PHOT_random"])

    add(d, "Nmde", b["gate5_mde_pp"])
    add(d, "NmdeSE", b["gate5_median_se_pp"])
    add(d, "Nclusters", b["gate5_n_clusters"])
    add(d, "NclustersPerLib", b["gate5_n_clusters"] // 4)
    _r = S.load_runs().groupby(["dataset", "n_start", "n_gain"]).size()
    add(d, "NgeeClusters", int(len(_r)))
    add(d, "NgeeClusterSize", int(_r.median()))

    sp = pd.read_csv(T / "gate23_spans_by_library.csv")
    qmap = {"representation": "Repr", "regressor": "Regr", "batch 10->100": "Batch"}
    for r in sp.itertuples():
        st = "Pooled" if r.stratum == "pooled" else LIBTAG[r.stratum]
        add(d, f"Nspan{qmap[r.quantity]}{st}", r.eb_span)
        add(d, f"Nspan{qmap[r.quantity]}{st}Lo", r.ci_lo)
        add(d, f"Nspan{qmap[r.quantity]}{st}Hi", r.ci_hi)
    add(d, "NspanReprPointEst", b["span_repr_eb"])
    add(d, "NspanRegrPointEst", b["span_regr_eb"])
    add(d, "NspanReprObserved", b["span_repr_observed"])
    add(d, "NspanRegrObserved", b["span_regr_observed"])
    add(d, "NspanReprNull", b["span_repr_null_expected"])
    add(d, "NspanRegrNull", b["span_regr_null_expected"])

    df = pd.read_csv(T / "gate23_span_differences.csv")
    cmap = {"representation - batch": "ReprBatch", "regressor - batch": "RegrBatch",
            "regressor - representation": "RegrRepr"}
    for r in df.itertuples():
        st = "Pooled" if r.stratum == "pooled" else LIBTAG[r.stratum]
        k = f"Ndiff{cmap[r.contrast]}{st}"
        add(d, k, r.diff)
        add(d, k + "Lo", r.ci_lo)
        add(d, k + "Hi", r.ci_hi)

    cc = pd.read_csv(T / "gate1_common_ceiling.csv")
    WORD = {0: "Zero", 1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five",
            6: "Six", 7: "Seven", 8: "Eight", 9: "Nine"}
    spell = lambda x: "".join(WORD[int(c)] for c in str(int(x)))
    for r in cc.itertuples():
        add(d, f"NceilS{spell(r.n_start)}G{spell(r.n_gain)}",
            100 * r.success_at_ceiling)
    g1 = pd.read_csv(T / "gate1_contrasts_vs_mde.csv")
    ten = g1[g1["from"] == 10]
    add(d, "NbatchTenMin", ten["gap_pp"].min())
    add(d, "NbatchTenMax", ten["gap_pp"].max())
    add(d, "NbatchBelowMDE", int((~g1["clears_mde"]).sum()))
    add(d, "NbatchContrasts", int(len(g1)))
    add(d, "NsignP", b["gate1_sign_test_p"])
    add(d, "Nstrata", b["gate1_n_independent_strata"])

    es = pd.read_csv(T / "gate4_stratified_eta_sq.csv")
    piv = es.pivot(index="factor", columns="stratum", values="partial_eta_sq")
    fmap = {"embedding": "Repr", "model": "Regr", "n_gain": "Batch",
            "acquisition": "Acq", "n_start": "Start"}
    for fac, tag in fmap.items():
        for st in ["pooled"] + S.DATASET_ORDER:
            if fac in piv.index and st in piv.columns and pd.notna(piv.loc[fac, st]):
                add(d, f"Neta{tag}{'Pooled' if st == 'pooled' else LIBTAG[st]}",
                    float(piv.loc[fac, st]))
    ratios = [piv.loc["embedding", ds] / piv.loc["embedding", "pooled"]
              for ds in S.DATASET_ORDER]
    add(d, "NetaReprRatioMin", min(ratios))
    add(d, "NetaReprRatioMax", max(ratios))
    add(d, "NetaReprCollapseRatio", b["gate4_eta_repr_collapse_ratio"])

    add(d, "NbestCombo", 100 * b["best_combo_success"])
    add(d, "NbestComboLo", 100 * b["best_combo_wilson_lo"])
    add(d, "NbestComboHi", 100 * b["best_combo_wilson_hi"])
    add(d, "NworstCombo", 100 * b["worst_combo_success"])
    bc = pd.read_csv(T / "boot_by_combination.csv")
    bc = bc[bc["population"] == "greedy"].sort_values("success_ratio", ascending=False)
    add(d, "NbestComboBootLo", 100 * float(bc.iloc[0]["boot_lo"]))
    add(d, "NbestComboBootHi", 100 * float(bc.iloc[0]["boot_hi"]))
    add(d, "NcombosClusters", int(bc.iloc[0]["n_clusters"]))
    add(d, "NmedianCombo", 100 * b["median_combo_success_greedy"])
    add(d, "NmcnemarSig", b["mcnemar_top15_n_significant"])
    add(d, "NmcnemarPairs", b["mcnemar_top15_n_pairs"])
    add(d, "NmcnemarMaxH", b["mcnemar_top15_max_abs_h"])
    m = pd.read_csv(T / "mcnemar_top15_greedy.csv")
    add(d, "NmcnemarMedianH", float(m["cohens_h"].abs().median()))
    add(d, "NmcnemarMaxDiff", f"{m['diff_pp'].abs().max():.1f}")
    cm = pd.read_csv(T / "cost_by_model.csv").set_index("model")
    for mdl, tag in (("ridge", "Ridge"), ("rf", "RF"), ("xgboost", "XGB"),
                     ("gaussian_process", "GP"), ("svr", "SVR"), ("mlp", "MLP"),
                     ("linear", "Linear")):
        add(d, f"Ncost{tag}", cm.loc[mdl, "successes_per_cpu_hour"])
        add(d, f"Nsucc{tag}", 100 * cm.loc[mdl, "success_ratio"])
    par = pd.read_csv(T / "pareto_combinations.csv")
    fr = par[par["pareto_cost"]].sort_values("cpu_hours_per_run").reset_index(drop=True)
    best = fr.iloc[-1]
    esm = fr[(fr.embedding == "esm2_t33_650M") & (fr.model == "ridge")].iloc[0]
    cheap = fr.iloc[0]
    add(d, "NfrontierN", int(len(fr)))
    add(d, "NfrontierRidge", int((fr["model"] == "ridge").sum()))
    add(d, "NcostRatio", best.cpu_hours_per_run / esm.cpu_hours_per_run)
    _mn = pd.read_csv(T / "mcnemar_top15_greedy.csv")
    _top = set(_mn["combo_a"]) | set(_mn["combo_b"])
    _cc = pd.read_csv(T / "cost_by_combination_greedy.csv")
    _cc = _cc[(_cc["embedding"] + " x " + _cc["model"]).isin(_top)]
    add(d, "NcostRatioTop", _cc["cpu_hours_per_run"].max() / _cc["cpu_hours_per_run"].min())
    add(d, "NcostTopN", int(len(_cc)))
    add(d, "NcostRatioCheap", best.cpu_hours_per_run / cheap.cpu_hours_per_run)
    add(d, "NesmRidgeSucc", 100 * esm.success_ratio)
    add(d, "NesmRidgeCost", esm.cpu_hours_per_run)
    add(d, "NbestCost", best.cpu_hours_per_run)
    add(d, "NcheapSucc", 100 * cheap.success_ratio)
    add(d, "NcheapCost", cheap.cpu_hours_per_run)
    add(d, "NcostGap", 100 * (best.success_ratio - esm.success_ratio))

    _lp = pd.read_csv(T / "library_properties.csv").set_index("dataset")
    _pre, _post = {}, {}
    for ds in S.DATASETS:
        _pre[ds] = int(_lp.loc[ds, "n_target_variants_total"])
        _post[ds] = _pre[ds] - int(_lp.loc[ds, "n_target_variants_removed_by_filter"])
        add(d, f"NtargetPre{LIBTAG[ds]}", _pre[ds])
        add(d, f"NtargetPost{LIBTAG[ds]}", _post[ds])
    add(d, "NtargetRangePre", f"{max(_pre.values()) / min(_pre.values()):.0f}")
    add(d, "NtargetRangePost", f"{max(_post.values()) / min(_post.values()):.0f}")

    mar = pd.read_csv(T / "success_marginals.csv")
    mar = mar[mar["population"] == "greedy"]
    for fac, tag in (("embedding", "Repr"), ("model", "Regr")):
        s = mar[mar["factor"] == fac].sort_values("success_ratio", ascending=False)
        add(d, f"N{tag}TopName", str(s.iloc[0]["level"]))
        add(d, f"N{tag}Top", 100 * s.iloc[0]["success_ratio"])
        add(d, f"N{tag}Bot", 100 * s.iloc[-1]["success_ratio"])
        add(d, f"N{tag}SpanPP", 100 * (s["success_ratio"].max() - s["success_ratio"].min()))

    pt = pd.read_csv(T / "pooling_paired_tests.csv")
    sig = pt[pt["significant_holm_0.05"]]
    add(d, "NpoolSig", int(len(sig)))
    add(d, "NpoolTotal", int(len(pt)))
    add(d, "NpoolMaxGain", float(sig["diff_pp"].max()))
    gr = pd.read_csv(T / "pooling_success_by_family_dataset.csv")
    rk = gr[(gr.family == "georgiev") & (gr.dataset == "RASK")].set_index("pooling")
    add(d, "NpoolRaskGlobal", 100 * rk.loc["global", "success_ratio"])
    add(d, "NpoolRaskSiteRuns", int(rk.loc["site", "n_runs"]))
    add(d, "NpoolRaskSiteSucc", int(rk.loc["site", "n_success"]))

    lp = pd.read_csv(T / "library_properties.csv").set_index("dataset")
    zs = pd.read_csv(T / "esm1v_zeroshot_baseline.csv").set_index("dataset")
    done = zs[zs["status"] == "computed"]
    for ds in done.index:
        add(d, f"Nzs{LIBTAG[ds]}", float(done.loc[ds, "spearman"]))
        add(d, f"NzsK{LIBTAG[ds]}", int(done.loc[ds, "top1pct_k"]))
        add(d, f"NzsN{LIBTAG[ds]}", int(done.loc[ds, "n_scored"]))
        add(d, f"NzsRecall{LIBTAG[ds]}", int(done.loc[ds, "top1pct_recall_of_target"]))
    add(d, "NzsLibs", int(len(done)))
    add(d, "NzsRecallTotal", int(done["top1pct_recall_of_target"].sum()))
    add(d, "NzsRhoMax", float(done["spearman"].max()))
    for ds in done.index:
        N_, k_ = int(done.loc[ds, "n_scored"]), int(done.loc[ds, "top1pct_k"])
        t_ = int(lp.loc[ds, "n_target_variants_total"])
        pr = 1.0
        for i in range(t_):
            pr *= (N_ - k_ - i) / (N_ - i)
        add(d, f"NzsNull{LIBTAG[ds]}", 100 * pr)
        add(d, f"NzsExp{LIBTAG[ds]}", t_ * k_ / N_)

    sd = pd.read_csv(T / "robustness_combo_seed_agreement.csv")
    add(d, "NseedRangeMedian", float(sd["range_pp"].median()))
    kw = pd.read_csv(T / "robustness_kendalls_w.csv").iloc[0]
    add(d, "NkendallW", float(kw["kendalls_W"]))
    add(d, "NkendallCells", int(kw["n_cells"]))

    lo = pd.read_csv(T / "robustness_leave_one_dataset_out.csv")
    add(d, "NlodoChanged", int((~lo["top1_unchanged"]).sum()))
    add(d, "NlodoTotal", int(len(lo)))
    add(d, "NlodoRhoMin", float(lo["spearman_rank_corr"].min()))

    add(d, "NeiWorsePooled", b["ei_worse_pooled_n_regressors"])
    add(d, "NeiBetterPHOT", b["ei_better_phot_n_regressors"])
    add(d, "NeiPhotGainMin", b["ei_phot_gain_min_pp"])
    add(d, "NeiPhotGainMax", b["ei_phot_gain_max_pp"])

    lp = pd.read_csv(T / "library_properties.csv").set_index("dataset")
    for ds in S.DATASETS:
        add(d, f"Nremoved{LIBTAG[ds]}", int(lp.loc[ds, "n_target_variants_removed_by_filter"]))
        add(d, f"Nddg{LIBTAG[ds]}", float(lp.loc[ds, "ddg_spearman_vs_fitness"]))
    add(d, "NddgMaxAbs", float(lp["ddg_spearman_vs_fitness"].abs().max()))
    add(d, "NfilterPctMin", 100 * float(lp["frac_excluded_by_filter"].min()))
    add(d, "NfilterPctMax", 100 * float(lp["frac_excluded_by_filter"].max()))
    add(d, "Ntimeouts", b["qc_n_status_timeout"] if "qc_n_status_timeout" in b
        else f["qc_n_status_timeout"])
    _rr = S.load_runs()
    _to = _rr[_rr["final_status"].astype(str).str.contains("timeout", case=False, na=False)]
    _tl = _to.groupby("dataset", observed=True).size()
    for ds in S.DATASETS:
        add(d, f"Ntimeouts{LIBTAG[ds]}", int(_tl.get(ds, 0)))
    _tree = {"rf", "xgboost", "lightgbm"}
    add(d, "NtimeoutTreePct", f"{100 * _to['model'].isin(_tree).mean():.0f}")
    sep = pd.read_csv(T / "si_separation_by_acquisition.csv").set_index("acquisition")
    add(d, "NrandomIdenticalPct", 100 * sep.loc["random", "frac_clusters_constant_outcome"])
    add(d, "NrandomEffective", int(sep.loc["random", "n_clusters"]))
    _rb = S.load_runs()
    add(d, "NrandomRuns", int((_rb["acquisition"] == "random").sum()))

    add(d, "NdesignRank", b["si_design_rank"])
    add(d, "NdesignCols", b["si_design_cols"])
    add(d, "NdesignCond", b["si_design_cond"])
    add(d, "NrandomConstPct", b["si_random_const_cluster_pct"])
    add(d, "NcensorSwing", b["si_censoring_max_swing_pp"])
    add(d, "NcensorTau", b["si_censoring_kendall_tau"])
    add(d, "NcensorGreedy", b["si_censoring_greedy_n"])
    add(d, "NglmmGeeCorr", b["headline_glmm_gee_point_corr"])
    add(d, "NglmmGeeMaxDiff", b["headline_glmm_gee_max_abs_diff"])
    add(d, "NglmmGeeSEratio", b["headline_glmm_gee_median_se_ratio"])
    runs_ = S.load_runs()
    tmo = runs_[runs_["final_status"].astype(str) == "timeout"]
    for ds in S.DATASETS:
        add(d, f"Ntimeout{LIBTAG[ds]}", int((tmo["dataset"] == ds).sum()))
    add(d, "NtimeoutTree",
        int(tmo["model"].isin(["rf", "xgboost", "lightgbm"]).sum()))

    import json as _json
    lay = _json.loads((T / "esmc_layer_summary.json").read_text())
    add(d, "NlayerCells", lay["esmc_layer_n_cells"])
    add(d, "NlayerGain", lay["esmc_layer_gain_heldout"])
    add(d, "NlayerGainLo", lay["esmc_layer_gain_heldout_q1"])
    add(d, "NlayerGainHi", lay["esmc_layer_gain_heldout_q3"])
    add(d, "NlayerGainNaive", lay["esmc_layer_gain_insample"])
    add(d, "NlayerBias", lay["esmc_layer_selection_bias"])
    add(d, "NlayerFracImproved", 100 * lay["esmc_layer_frac_improved_heldout"])
    add(d, "NlayerDepth", 100 * lay["esmc_layer_best_depth_frac"])
    add(d, "NlayerNsixhundred", lay["esmc_layer_n_layers_600m"])
    add(d, "NlayerNthreehundred", lay["esmc_layer_n_layers_300m"])

    cov = _json.loads((T / "ddg_coverage_summary.json").read_text())
    def _pct(x: float) -> str:
        return f"{x:.2f}" if x < 1 else (f"{x:.1f}" if x < 100 else f"{x:.0f}")

    for ds in S.DATASETS:
        add(d, f"NddgScoredPct{LIBTAG[ds]}", _pct(cov[f"ddg_frac_scored_{ds}"]))
        add(d, f"NddgScoredN{LIBTAG[ds]}", cov[f"ddg_n_scored_{ds}"])
        add(d, f"NddgRhoScored{LIBTAG[ds]}", cov[f"ddg_rho_scored_{ds}"])
        add(d, f"NseedTiedPct{LIBTAG[ds]}", cov[f"seed_frac_tied_{ds}"])
        add(d, f"NseedPool{LIBTAG[ds]}", cov[f"seed_pool_size_{ds}"])
        add(d, f"NseedStartFracPool{LIBTAG[ds]}", _pct(cov[f"seed_nstart_frac_pool_{ds}"]))
        add(d, f"NseedPoolMaxStable{LIBTAG[ds]}", f"{cov[f'seed_poolmax_stable_{ds}']:.3f}")
        add(d, f"NseedPoolMaxHeap{LIBTAG[ds]}", f"{cov[f'seed_poolmax_heap_{ds}']:.3f}")
        add(d, f"NstartFracMax{LIBTAG[ds]}", cov[f"start_frac_libmax_{ds}"])
    _o = pd.read_csv(T / "starting_set_order_statistic.csv")
    _grp = _o[_o["dataset"] != "YAP1"]["residual"].abs().max()
    add(d, "NstartOrdstatMaxResidGRP", f"{_grp:.3f}")
    add(d, "NstartOrdstatResidYAPone",
        f"{_o[_o['dataset'] == 'YAP1']['residual'].abs().max():.3f}")
    aa = _json.loads((T / "assay_accounting_summary.json").read_text())
    _acq = pd.read_csv(T / "acquisition_matched_budget.csv")
    _bat = pd.read_csv(T / "batch_matched_budget.csv")
    _rnd = pd.read_csv(T / "random_arm_null.csv")
    _ratio = [aa[f"assay_ratio_ei_greedy_{x}"] for x in S.DATASETS]
    add(d, "NassayRatioMin", f"{min(_ratio):.2f}")
    add(d, "NassayRatioMax", f"{max(_ratio):.2f}")
    add(d, "NmatchedBudget", 400)
    for ds in S.DATASETS:
        add(d, f"NacqMatched{LIBTAG[ds]}", f"{abs(aa[f'acq_matched_diff_{ds}']):.1f}")
        add(d, f"NbatchMatched{LIBTAG[ds]}", f"{abs(aa[f'batch_matched_diff_{ds}']):.1f}")
    add(d, "NacqMatchedPHOTlo", f"{aa['acq_matched_lo_PHOT']:.1f}")
    add(d, "NacqMatchedPHOThi", f"{aa['acq_matched_hi_PHOT']:.1f}")
    _p100 = _acq[(_acq["dataset"] == "PHOT") & (_acq["budget_acquired"] == 100)
                 & (_acq["convention"] == "censored_as_failure")]["diff_pp"].iloc[0]
    add(d, "NacqPHOTatHundred", f"{_p100:.1f}")
    _pex = _acq[(_acq["dataset"] == "PHOT") & (_acq["budget_acquired"] == 400)
                & (_acq["convention"] == "censored_excluded")]["diff_pp"].iloc[0]
    add(d, "NacqMatchedPHOTexcl", f"{_pex:.1f}")
    _cen = [aa[f"acq_censored_pct_{x}"] for x in S.DATASETS]
    add(d, "NacqCensorMin", f"{min(_cen):.0f}")
    add(d, "NacqCensorMax", f"{max(_cen):.0f}")
    _bm = [abs(aa[f"batch_matched_diff_{x}"]) for x in S.DATASETS]
    add(d, "NbatchMatchedMin", f"{min(_bm):.1f}")
    add(d, "NbatchMatchedMax", f"{max(_bm):.1f}")
    _small = _bat[_bat["n_gain"] == 10]
    _large = _bat[_bat["n_gain"] == 100]
    add(d, "NbatchEntitledSmall", int(_small["entitled_retrains_at_400"].iloc[0]))
    add(d, "NbatchEntitledLarge", int(_large["entitled_retrains_at_400"].iloc[0]))
    add(d, "NbatchRetrainSmall", int(_small["median_retrains_at_400"].median()))
    add(d, "NbatchRetrainLarge", int(_large["median_retrains_at_400"].median()))
    _g = _bat[_bat["dataset"] == "GFP"]
    add(d, "NbatchGFPreportedLarge",
        f"{_g[_g['n_gain'] == 100]['success_as_reported'].iloc[0]:.0f}")
    add(d, "NbatchGFPmatchedLarge",
        f"{_g[_g['n_gain'] == 100]['success_at_400'].iloc[0]:.0f}")
    _r10 = _rnd[(_rnd["dataset"] == "GFP") & (_rnd["n_gain"] == 10)]
    add(d, "NrandomNullSpentGFPten", f"{_r10['null_at_spent'].mean():.0f}")
    add(d, "NrandomNullFullGFPten", f"{_r10['null_at_full_budget'].mean():.0f}")
    _oo = pd.read_csv(T / "starting_set_order_statistic.csv")
    _ob = pd.read_csv(T / "starting_set_by_library_nstart.csv")
    for ds in S.DATASETS:
        _e = _oo[_oo["dataset"] == ds].sort_values("n_start")["expected_gap_pp"]
        _o = _ob[_ob["dataset"] == ds].sort_values("n_start")["gap_pp_mean"]
        add(d, f"NstartGapExp{LIBTAG[ds]}Near", f"{_e.min():.1f}")
        add(d, f"NstartGapExp{LIBTAG[ds]}Far", f"{_e.max():.1f}")
        add(d, f"NstartGapObs{LIBTAG[ds]}Near", f"{_o.min():.2f}")
        add(d, f"NstartGapObs{LIBTAG[ds]}Far", f"{_o.max():.2f}")

    _sp = pd.read_csv(T / "spans_by_outcome.csv")
    _pv = _sp.pivot_table(index=["stratum", "quantity"], columns="outcome", values="eb_span")
    _pv["ratio"] = _pv.max(axis=1) / _pv.min(axis=1)
    _rt = _pv.reset_index().groupby("quantity")["ratio"].agg(["min", "max"])
    add(d, "NspanRangeBatchMin", f"{_rt.loc['batch 10->100', 'min']:.1f}")
    add(d, "NspanRangeBatchMax", f"{_rt.loc['batch 10->100', 'max']:.1f}")
    add(d, "NspanRangeModelMax",
        f"{max(_rt.loc['regressor', 'max'], _rt.loc['representation', 'max']):.1f}")
    _sm = _json.loads((T / "spans_matched_summary.json").read_text())
    _LK = {"GFP": "GFP", "PHOT": "PHOT", "RASK": "RASK", "YAP1": "YAPone", "pooled": "Pooled"}
    for st, tag in _LK.items():
        for q in ("repr", "regr", "batch"):
            add(d, f"NspanM{q.capitalize()}{tag}", f"{_sm[f'spanmatched_{q}_{st.lower()}']:.2f}")
    _dfo = pd.read_csv(T / "span_differences_by_outcome.csv")
    _dfo = _dfo[(_dfo["outcome"] == "success_matched")
                & (_dfo["contrast"] == "representation - batch")].set_index("stratum")
    for st, tag in _LK.items():
        r = _dfo.loc[st]
        add(d, f"NdiffMReprBatch{tag}", f"{r['diff']:+.2f}")
        add(d, f"NdiffMReprBatch{tag}Lo", f"{r['ci_lo']:+.2f}")
        add(d, f"NdiffMReprBatch{tag}Hi", f"{r['ci_hi']:+.2f}")

    for ds in S.DATASETS:
        add(d, f"NbatchMDE{LIBTAG[ds]}", f"{aa[f'batch_mde_{ds}']:.1f}")
    add(d, "NbatchMDEmin", f"{aa['batch_mde_min']:.1f}")
    add(d, "NbatchMDEmax", f"{aa['batch_mde_max']:.1f}")
    add(d, "NbatchMaterialPP", f"{aa['batch_material_pp']:.0f}")
    for ds in S.DATASETS:
        add(d, f"NbatchMDEnorm{LIBTAG[ds]}", f"{aa[f'batch_mde_normal_{ds}']:.1f}")
        add(d, f"NbatchHetSD{LIBTAG[ds]}", f"{aa[f'batch_het_sd_{ds}']:.1f}")
        add(d, f"NbatchHetNstart{LIBTAG[ds]}", f"{aa[f'batch_het_nstart_{ds}']:.1f}")
        add(d, f"NbatchP{LIBTAG[ds]}", f"{aa[f'batch_ten_hundred_p_{ds}']:.4f}")
    add(d, "NbatchSEmin", f"{min(aa[f'batch_se_{k}'] for k in S.DATASETS):.2f}")
    add(d, "NbatchSEmax", f"{max(aa[f'batch_se_{k}'] for k in S.DATASETS):.2f}")
    _cens = pd.read_csv(T / "censoring_by_library_arm.csv").set_index("dataset")
    add(d, "NcensGreedyPHOT", f"{_cens.loc['PHOT', 'censored_greedy_pct']:.0f}")
    add(d, "NcensEiPHOT", f"{_cens.loc['PHOT', 'censored_ei_pct']:.0f}")
    add(d, "NcensDiffAbsMax", f"{aa['cens_greedy_minus_ei_absmax']:.0f}")

    isc = _json.loads((T / "interaction_scale_summary.json").read_text())
    _bc = pd.read_csv(T / "heterogeneity_cr2.csv")
    _b = _bc[_bc["factor"] == "batch size"].set_index("outcome")
    add(d, "NhetBatchQterm", f"{_b.loc['success', 'Q_cr2']:.0f}")
    add(d, "NhetBatchQmatch", f"{_b.loc['success_matched', 'Q_cr2']:.0f}")
    add(d, "NhetBatchIsqTerm", f"{_b.loc['success', 'i2_cr2']:.0f}")
    add(d, "NhetBatchIsqMatch", f"{_b.loc['success_matched', 'i2_cr2']:.0f}")
    add(d, "NhetDf", int(_b.loc["success", "df"]))
    _LK2 = {"pooled": "Pooled", "GFP": "GFP", "YAP1": "YAPone", "RASK": "RASK",
            "PHOT": "PHOT"}
    for st, tag in _LK2.items():
        add(d, f"NrdRepr{tag}", f"{isc[f'rd_repr_{st}']:.1f}")
        add(d, f"NrdRegr{tag}", f"{isc[f'rd_regr_{st}']:.1f}")
        add(d, f"NrdDiff{tag}", f"{isc[f'rd_regr_minus_repr_{st}']:+.1f}")
        add(d, f"NrdDiff{tag}Lo", f"{isc[f'rd_regr_minus_repr_lo_{st}']:+.1f}")
        add(d, f"NrdDiff{tag}Hi", f"{isc[f'rd_regr_minus_repr_hi_{st}']:+.1f}")

    rk = _json.loads((T / "rank_vector_summary.json").read_text())
    _M = pd.read_csv(T / "rank_vector_vs_pooled.csv").set_index("stratum")
    _P = pd.read_csv(T / "rank_repr_vs_regr.csv").set_index("stratum")
    add(d, "NrankNboot", rk["rank_nboot"])
    add(d, "NrankPooledVector", rk["rank_pooled_vector"].replace(" > ", " $>$ "))
    add(d, "NrankNmatch", int(_M["equals_pooled_observed"].sum()))
    add(d, "NrankNlibs", int(len(_M)))
    for ds in S.DATASETS:
        add(d, f"NrankPpooled{LIBTAG[ds]}", f"{_M.loc[ds, 'p_equals_pooled']:.3f}")
        add(d, f"NrankPmodal{LIBTAG[ds]}", f"{_M.loc[ds, 'p_modal_vector']:.2f}")
        add(d, f"NrankNvec{LIBTAG[ds]}", int(_M.loc[ds, "n_distinct_vectors"]))
        add(d, f"NrankPreprRegr{LIBTAG[ds]}",
            f"{_P.loc[ds, 'p_representation_outranks_regressor']:.3f}")
    add(d, "NrankPmodalMin", f"{_M['p_modal_vector'].min():.2f}")
    add(d, "NrankPmodalMax", f"{_M['p_modal_vector'].max():.2f}")
    add(d, "NrankNvecMin", int(_M["n_distinct_vectors"].min()))
    add(d, "NrankNvecMax", int(_M["n_distinct_vectors"].max()))

    b32 = _json.loads((T / "span_scale_summary.json").read_text())
    sg = _json.loads((T / "smallG_summary.json").read_text())
    _A = pd.read_csv(T / "span_vs_between_level_sd.csv")
    _C = pd.read_csv(T / "clustering_unit_comparison.csv").set_index("stratum")
    _T15 = pd.read_csv(T / "smallG_interval_sensitivity.csv")
    _T15 = _T15[_T15["quantiles"] == "t15"].set_index("dataset")
    STR = {"pooled": "Pooled", "GFP": "GFP", "YAP1": "YAPone", "RASK": "RASK",
           "PHOT": "PHOT"}
    QT = {"representation": "Repr", "regressor": "Regr", "batch 10->100": "Batch"}
    for st, stag in STR.items():
        s = _A[_A["stratum"] == st].set_index("quantity")
        for q, qtag in QT.items():
            add(d, f"Nsd{qtag}{stag}", f"{s.loc[q, 'between_level_sd']:.2f}")
        add(d, f"NsdDiff{stag}", f"{s.loc['regressor - representation (sd)', 'span']:+.3f}")
        add(d, f"NspanDiff{stag}", f"{b32[f'b32_span_regr_minus_repr_{st}']:+.2f}")
        _r = abs(s.loc["regressor - representation (span)", "span"]) / max(
            abs(s.loc["regressor - representation (sd)", "span"]), 1e-9)
        add(d, f"NsdRatio{stag}", f"{_r:.1f}")
    for ds in S.DATASETS:
        add(d, f"NsdDiffLo{LIBTAG[ds]}", f"{_T15.loc[ds, 'ci_lo']:+.3f}")
        add(d, f"NsdDiffHi{LIBTAG[ds]}", f"{_T15.loc[ds, 'ci_hi']:+.3f}")
    add(d, "NsmallGgroups", sg["smallG_groups"])
    add(d, "NsmallGinfl", f"{sg['smallG_inflation']:.2f}")
    add(d, "NsmallGchanges", sg["smallG_verdict_changes"])
    add(d, "NclustWorstTerm", str(sg["clust_worst_term_PHOT"])
        .replace("C(nstart)[T.", "$\\nstart = ").replace("]", "$"))
    add(d, "NclustWorstRatio", f"{sg['clust_worst_ratio_PHOT']:.1f}")
    add(d, "NclustNaboveTwo", sg["clust_n_above_two"])
    add(d, "NclustNterms", sg["clust_n_terms"])
    add(d, "NclustGroupsCoarse", b32["b33_groups_coarse_lib"])
    add(d, "NclustGroupsFine", b32["b33_groups_fine_lib"])
    add(d, "NclustRatioPooled", f"{b32['b33_ratio_median_pooled']:.2f}")
    _cr = _C[_C.index != "pooled"]["median_se_ratio_fine_over_coarse"]
    add(d, "Nclustratiorange", f"{_cr.min():.2f}--{_cr.max():.2f}")
    for st, stag in STR.items():
        add(d, f"NrdSdDiff{stag}", f"{isc[f'rdsd_regr_minus_repr_{st}']:+.2f}")
        add(d, f"NrdSdDiff{stag}Lo", f"{isc[f'rdsd_regr_minus_repr_lo_{st}']:+.2f}")
        add(d, f"NrdSdDiff{stag}Hi", f"{isc[f'rdsd_regr_minus_repr_hi_{st}']:+.2f}")
    _rds = pd.read_csv(T / "spans_risk_difference.csv")
    _rds = _rds[_rds["quantity"] == "regressor - representation"].set_index("stratum")
    for st, stag in STR.items():
        add(d, f"NrdSpanDiff{stag}", f"{_rds.loc[st, 'span_pp']:+.1f}")

    fam = _json.loads((T / "resolution_by_family.json").read_text())
    add(d, "NmdeHolm", f"{fam['mde_top15_holm_pp']:.1f}")
    add(d, "NmdeUnadj", f"{fam['mde_top15_unadjusted_pp']:.2f}")
    add(d, "NmdeInflation", f"{fam['mde_top15_inflation']:.2f}")
    add(d, "NmdeAlphaHolm", str(fam["mde_top15_alpha_holm"]).replace("e-0", r"\times 10^{-")
        + "}")
    add(d, "NmdeHUnadj", f"{fam['mde_h_unadjusted']:.2f}")
    add(d, "NmdeHHolm", f"{fam['mde_h_holm']:.2f}")
    add(d, "NmdeBatchPooled", f"{fam['mde_batch_pooled_pp']:.1f}")
    add(d, "NmdeBatchPooledHolm", f"{fam['mde_batch_pooled_holm_pp']:.1f}")
    add(d, "NmdeBatchPooledClusters", fam["mde_batch_pooled_clusters"])
    add(d, "NmdeRandom", f"{fam['mde_random_pp']:.1f}")
    add(d, "NmdeAlpha", f"{fam['mde_alpha']:.2f}")
    add(d, "NmdePower", int(100 * fam["mde_power"]))
    _F = pd.read_csv(T / "resolution_by_family.csv")
    _bl = _F[_F["family"].str.startswith("batch contrasts,") &
             (_F["family"] != "batch contrasts, pooled")]
    add(d, "NmdeFamilyMin", f"{_F['mde_adjusted_pp'].min():.1f}")
    add(d, "NmdeFamilyMax", f"{_F['mde_adjusted_pp'].max():.1f}")
    add(d, "NmdeFamilyRatio", f"{_F['mde_adjusted_pp'].max() / _F['mde_adjusted_pp'].min():.0f}")

    eb = _json.loads((T / "endpoint_budget_summary.json").read_text())
    _E = pd.read_csv(T / "endpoint_sensitivity.csv")
    _D = pd.read_csv(T / "endpoint_definitions.csv")
    _rel = _E[_E["endpoint"].str.contains("of max")]
    _pp = _rel[_rel["dataset"] == "PHOT"]
    add(d, "NendPhotEiMin", f"{_pp['ei_minus_greedy'].min():+.1f}")
    add(d, "NendPhotEiMax", f"{_pp['ei_minus_greedy'].max():+.1f}")
    add(d, "NendPhotTargetsMax", int(_D[(_D["dataset"] == "PHOT")
                                        & _D["endpoint"].str.contains("of max")]
                                     ["n_at_or_above"].max()))
    add(d, "NendBatchMax", f"{_E['batch_ten_minus_hundred'].max():+.1f}")
    add(d, "NendBatchCells", int(len(_E)))
    add(d, "NendCeilMin", f"{_E[_E['endpoint'] == 'top 1%']['success_pct'].min():.1f}")
    add(d, "NendCeilMax", f"{_E[_E['endpoint'] == 'top 1%']['success_pct'].max():.1f}")
    add(d, "NendPhotTargetsPct", int(_D[(_D["dataset"] == "PHOT")
                                        & (_D["endpoint"] == "top 1%")]
                                     ["n_at_or_above"].iloc[0]))
    add(d, "NendCensorMax", f"{eb['b51_max_censored_pct']:.0f}")
    _ss = _json.loads((T / "starting_set_summary.json").read_text())
    for ds in S.DATASETS:
        add(d, f"NbudgetFrac{LIBTAG[ds]}", f"{_ss[f'budget_frac_{ds}']:.1f}")
    add(d, "NbudgetRsqBudget", f"{eb['b61_r2_budget']:.2f}")
    add(d, "NbudgetRsqDensity", f"{eb['b61_r2_density']:.2f}")
    add(d, "NbudgetPbudget", f"{eb['b61_p_budget']:.2f}")
    add(d, "NbudgetCollin", f"{eb['b61_collinearity_r']:+.2f}")
    add(d, "NbudgetRsqStart", f"{eb['b61_r2_start']:.2f}")
    add(d, "NbudgetPstart", f"{eb['b61_p_start']:.2f}")
    add(d, "NbudgetCollinStart", f"{eb['b61_collinearity_start_r']:+.2f}")
    _fam2 = pd.read_csv(T / "resolution_by_family.csv").set_index("family")
    add(d, "NbatchMDEGFPscreened", f"{_fam2.loc['batch contrasts, GFP', 'mde_adjusted_pp']:.1f}")
    for ds in S.DATASETS:
        add(d, f"NbatchSE{LIBTAG[ds]}", f"{aa[f'batch_se_{ds}']:.2f}")

    ex = _json.loads((T / "extension_summary.json").read_text())
    add(d, "NextReprTotal", ex["ext_n_repr_total"])
    add(d, "NextReprNew", ex["ext_n_repr_new"])
    add(d, "NextRuns", ex["ext_n_runs"])
    add(d, "NextBestPct", f"{ex['ext_best_pct']:.1f}")
    for tag, mac in (("esmc_600m", "Esmc"), ("slae", "Slae"),
                     ("site_slae", "SiteSlae"), ("delta_slae", "DeltaSlae")):
        add(d, f"NextRank{mac}", ex[f"ext_rank_{tag}"])
        add(d, f"NextPct{mac}", f"{ex[f'ext_pct_{tag}']:.1f}")
        add(d, f"NextLo{mac}", f"{ex[f'ext_lo_{tag}']:.1f}")
        add(d, f"NextHi{mac}", f"{ex[f'ext_hi_{tag}']:.1f}")
    _pl = pd.read_csv(T / "extension_per_library_rank.csv")
    for ds in S.DATASETS:
        r = _pl[(_pl["dataset"] == ds) & (_pl["embedding"] == "site:slae")].iloc[0]
        add(d, f"NextSiteSlaeRank{LIBTAG[ds]}", int(r["rank"]))

    ar = _json.loads((T / "acquisition_resolution.json").read_text())
    add(d, "NacqResolvedPooled", int(ar["n_pooled_resolved"]))
    add(d, "NacqResolvedPHOT", int(ar["n_phot_resolved"]))

    af = _json.loads((T / "amortised_frontier.json").read_text())
    add(d, "NamortEncodeH", f"{af['encode_hours_per_representation_all_libraries']:.1f}")
    add(d, "NamortShared", f"{af['runs_sharing_one_encoding']:,}")
    for _k, _tag in (("fit_only", "Fit"), ("per_corpus", "Corpus"), ("per_campaign", "Campaign")):
        add(d, f"NamortPoints{_tag}", int(af[f"{_k}_n_points"]))
        add(d, f"NamortRidge{_tag}", int(af[f"{_k}_n_ridge"]))
    _fa = pd.read_csv(T / "amortised_frontier.csv")
    _plm = _fa[_fa["is_plm"] & (_fa["model"] == "ridge")]["campaign_hours"].min()
    _desc = _fa[~_fa["is_plm"]]["campaign_hours"].min()
    add(d, "NamortPLMcampaign", f"{_plm:.2f}")
    add(d, "NamortDescCampaign", f"{_desc:.4f}")
    add(d, "NamortRatio", f"{_plm / _desc:.0f}")

    dp = _json.loads((T / "data_provenance.json").read_text())
    add(d, "NpgVersion", str(dp["proteingym_version"]))
    add(d, "NpgDoi", str(dp["zenodo_doi"]))
    add(d, "NpgArchiveMd", str(dp["archive_md5"]))
    add(d, "NpgRetrieved", str(dp["retrieved"]))

    pr = _json.loads((T / "phot_release_diff.json").read_text())
    add(d, "NphotPGrows", f"{pr['pg_rows']:,}")
    add(d, "NphotOurRows", f"{pr['our_rows']:,}")
    add(d, "NphotDelta", int(pr["delta"]))
    add(d, "NphotDeltaNormLo", f"{pr['norm_min']:.2f}")
    add(d, "NphotDeltaNormHi", f"{pr['norm_max']:.2f}")
    add(d, "NphotDeltaAtTarget", int(pr["n_at_target"]))

    _ld = pd.read_csv(T / "library_properties.csv").set_index("dataset")
    for ds in S.DATASETS:
        _post = (_ld.loc[ds, "n_target_variants_total"]
                 - _ld.loc[ds, "n_target_variants_removed_by_filter"])
        add(d, f"Ndensity{LIBTAG[ds]}", f"{1e5 * _post / _ld.loc[ds, 'n_variants_filtered']:.1f}")

    _lpm = pd.read_csv(T / "library_properties.csv").set_index("dataset")
    for ds in S.DATASETS:
        add(d, f"Nmaxmut{LIBTAG[ds]}", int(_lpm.loc[ds, "max_mutations_per_variant"]))
        add(d, f"Nmedmut{LIBTAG[ds]}", int(_lpm.loc[ds, "median_mutations_per_variant"]))
    add(d, "NlibsDoubleCapped",
        int((_lpm.loc[list(S.DATASETS), "max_mutations_per_variant"] <= 2).sum()))

    sx = _json.loads((T / "seed_exclusion_bias.json").read_text())
    add(d, "NseedQmax", f"{sx['q_max_pct']:.1f}")
    add(d, "NseedQmaxLib", str(sx["q_max_dataset"]))
    add(d, "NseedQmaxStart", f"{sx['q_max_nstart']:,}")
    add(d, "NseedAttenMin", f"{sx['attenuation_min']:.3f}")
    add(d, "NseedQmedian", f"{sx['q_median_pct']:.0f}")

    uc = _json.loads((T / "uncertainty_calibration.json").read_text())
    ca = _json.loads((T / "calibration_vs_acquisition.json").read_text())
    add(d, "NcalBootNinety", f"{uc['bootstrap_cov95']:.0f}")
    add(d, "NcalBootEighty", f"{uc['bootstrap_cov80']:.0f}")
    add(d, "NcalBootFifty", f"{uc['bootstrap_cov50']:.0f}")
    add(d, "NcalGPninety", f"{uc['by_source']['native_gp']['cov95']:.0f}")
    add(d, "NcalTreeNinety", f"{uc['by_source']['native_tree']['cov95']:.0f}")
    add(d, "NcalRho", f"{ca['calib_acq_rho']:+.2f}")
    add(d, "NcalRhoP", f"{ca['calib_acq_p']:.3f}")
    add(d, "NcalBootDeficit", f"{ca['ei_deficit_bootstrap']:+.1f}")
    add(d, "NcalNativeDeficit", f"{ca['ei_deficit_native']:+.1f}")
    add(d, "NcalNboot", int(ca["n_bootstrap_regressors"]))
    add(d, "NcalNnative", int(ca["n_native_regressors"]))

    sm = _json.loads((T / "study_multiplicity.json").read_text())
    add(d, "NmultFamilies", int(sm["n_families"]))
    add(d, "NmultComparisons", int(sm["n_comparisons"]))
    add(d, "NmultFwer", f"{sm['fwer_family_adjusted_pct']:.0f}")
    add(d, "NmultFwerNaive", f"{sm['fwer_unadjusted_pct']:.1f}")
    _ba = sm["bonferroni_alpha"]
    _e = int(np.floor(np.log10(_ba)))
    add(d, "NmultAlpha", rf"${_ba / 10 ** _e:.1f} \times 10^{{{_e}}}$")
    add(d, "NmultMdeNow", f"{sm['mde_leading_family_pp']:.1f}")
    add(d, "NmultMdeWide", f"{sm['mde_leading_family_studywide_pp']:.1f}")
    add(d, "NmultInflation", f"{sm['inflation']:.2f}")
    add(d, "NmultMaxInflation", f"{sm['max_inflation']:.2f}")
    add(d, "NmultTopNS", int(sm["top15_ns_at_studywide"]))
    add(d, "NmultTopN", int(sm["top15_n"]))

    es = _json.loads((T / "env_sensitivity_summary.json").read_text())
    add(d, "NenvMatched", f"{es['n_matched']:,}")
    add(d, "NenvAgree", f"{es['run_level_agreement_pct']:.1f}")
    add(d, "NenvRho", f"{es['cell_spearman']:.2f}")
    add(d, "NenvMaxDiff", f"{es['cell_max_abs_diff_pp']:.1f}")
    add(d, "NenvXoverA", f"{es['crossover_orig']:.0f}")
    add(d, "NenvXoverB", f"{es['crossover_rerun']:.0f}")

    gr = _json.loads((T / "gb1_robustness_summary.json").read_text())
    add(d, "NgbRuns", f"{gr['n_runs']:,}")
    add(d, "NgbXover", f"{gr['crossover_assays_top01pct']:.0f}")
    add(d, "NgbConvRatio", f"{gr['convention']['ratio']:.1f}")
    add(d, "NgbConvTerm", f"{gr['convention']['as terminated']['span_pp']:.1f}")
    add(d, "NgbConvMatched", f"{gr['convention']['matched at 400']['span_pp']:.1f}")
    _gx = pd.read_csv(T / "gb1_crossover.csv")
    _gt = _gx[_gx["endpoint"] == "top 0.1%"].set_index("budget")
    add(d, "NgbXoverLow", f"{_gt.loc[100, 'diff_pp']:+.1f}")
    add(d, "NgbXoverHigh", f"{_gt.loc[400, 'diff_pp']:+.1f}")
    _g95 = _gx[_gx["endpoint"] == "0.95 x max"]
    add(d, "NgbBelowFloor", int(_g95["below_floor"].sum()))
    add(d, "NgbFloorMaxRate", f"{_g95[['succ_ngain10_pct', 'succ_ngain100_pct']].max().max():.1f}")
    _gs = pd.read_csv(T / "gb1_separability.csv").set_index("endpoint")
    add(d, "NgbSepSpread", f"{_gs.loc['top 0.1%', 'spread_pp']:.2f}")
    add(d, "NgbSepCombos", int(_gs.loc["top 0.1%", "n_combos"]))
    add(d, "NgbSepTargets", int(_gs.loc["top 0.1%", "n_targets"]))
    add(d, "NgbTargetsDefault", int(_gs.loc["0.95 x max", "n_targets"]))
    _gd = pd.read_csv(S.ROOT / "mldex" / "results" / "mldex_gb1.csv",
                      usecols=["run_id", "embedding", "model", "wall_s"]).drop_duplicates("run_id")
    add(d, "NgbRepr", int(_gd["embedding"].nunique()))
    _ge = _gd[_gd["embedding"] == "esm2_t33_650M"].groupby("model")["wall_s"].mean()
    add(d, "NgbCostRatio", f"{_ge.max() / _ge.min():.0f}")

    vs = _json.loads((T / "variance_scale_summary.json").read_text())
    add(d, "NvarScaleAgree", int(vs["n_agreeing"]))
    add(d, "NvarScaleStrata", int(vs["n_strata"]))
    add(d, "NvarScaleRhoFT", f"{vs['mean_rho_ft']:.2f}")
    add(d, "NvarScaleRhoDev", f"{vs['mean_rho_deviance']:.2f}")
    _vd = pd.read_csv(T / "variance_scale_decompositions.csv")
    _vp = _vd[_vd["stratum"] == "pooled"].set_index("factor")
    add(d, "NvarScaleReprRaw", f"{_vp.loc['representation', 'ols_raw']:.4f}")
    add(d, "NvarScaleReprFT", f"{_vp.loc['representation', 'ft_arcsine']:.4f}")
    _vr = _vd[_vd["stratum"] == "RASK"].set_index("factor")
    add(d, "NvarScaleRASKreprFT", f"{_vr.loc['representation', 'ft_arcsine']:.3f}")
    add(d, "NvarScaleRASKregrFT", f"{_vr.loc['regressor', 'ft_arcsine']:.3f}")
    add(d, "NvarScaleRASKreprDev", f"{_vr.loc['representation', 'deviance']:.3f}")
    add(d, "NvarScaleRASKregrDev", f"{_vr.loc['regressor', 'deviance']:.3f}")

    gp = _json.loads((T / "gb1_prefilter_summary.json").read_text())
    add(d, "NgbNvariants", f"{gp['n_variants']:,}")
    add(d, "NgbHits", f"{gp['n_hits_g41']:,}")
    add(d, "NgbHitsPct", f"{gp['pct_hits_g41']:.1f}")
    add(d, "NgbWTorBetter", f"{gp['n_wt_or_better_g41']:,}")
    add(d, "NgbTargets", int(gp["n_target_clearing"]))
    add(d, "NgbTargetsDeleted", f"{gp['pct_targets_deleted']:.0f}")
    add(d, "NgbMinDDG", f"{gp['g41_min_ddg']:.1f}")
    add(d, "NgbMedDDG", f"{gp['g41_median_ddg']:.0f}")
    add(d, "NgbMaxDDG", f"{gp['g41_max_ddg']:.0f}")
    add(d, "NgbMedDDGforty", f"{gp['pos40_median_ddg']:.1f}")
    add(d, "NgbTolerated", int(gp["n_tolerated_g41"]))
    add(d, "NgbPassAdditive", f"{gp['pct_pass_additive']:.2f}")
    add(d, "NgbCut", f"{gp['ddg_cut']:.1f}")

    cs = _json.loads((T / "censoring_contrasts_summary.json").read_text())
    add(d, "NcensAcqSwing", f"{cs['cens_acq_swing_max']:.2f}")
    add(d, "NcensBatchSwing", f"{cs['cens_batch_swing_max']:.2f}")
    add(d, "NcensAcqPHOTmin", f"{cs['cens_acq_phot_min']:.1f}")
    add(d, "NcensAcqPHOTmax", f"{cs['cens_acq_phot_max']:.1f}")
    add(d, "NcensXoverMin", f"{cs['cens_xover_min']:.0f}")
    add(d, "NcensXoverMax", f"{cs['cens_xover_max']:.0f}")
    add(d, "NcensXoverSwing", f"{cs['cens_xover_pooled_swing']:.0f}")
    add(d, "NcensCensored", f"{cs['cens_n_censored']:,}")
    add(d, "NcensPct", f"{cs['cens_n_excluded_pct']:.2f}")

    sb = _json.loads((T / "shrinkage_bias_summary.json").read_text())
    add(d, "NshrinkNsim", f"{sb['shrink_nsim']:,}")
    add(d, "NshrinkKrepr", int(sb["shrink_k_repr"]))
    add(d, "NshrinkKregr", int(sb["shrink_k_regr"]))
    _SC = pd.read_csv(T / "shrinkage_bias_contrast.csv")
    _SB = pd.read_csv(T / "shrinkage_bias_by_factor.csv")
    add(d, "NshrinkSpanBiasMin", f"{100 * _SC['span_diff_rel'].abs().min():.0f}")
    add(d, "NshrinkSpanBiasMax", f"{100 * _SC['span_diff_rel'].abs().max():.0f}")
    add(d, "NshrinkSdBiasMin", f"{100 * _SC['sd_diff_rel'].abs().min():.1f}")
    add(d, "NshrinkSdBiasMax", f"{100 * _SC['sd_diff_rel'].abs().max():.1f}")
    add(d, "NshrinkRatio", f"{_SC['span_diff_rel'].abs().max() / _SC['sd_diff_rel'].abs().max():.0f}")
    add(d, "NshrinkSpanOverTauMany", f"{_SB[_SB['factor'] == 'representation']['span_over_tau'].mean():.1f}")
    add(d, "NshrinkSpanOverTauFew", f"{_SB[_SB['factor'] == 'regressor']['span_over_tau'].mean():.1f}")
    _obsR = pd.read_csv(T / "span_vs_between_level_sd.csv")
    _obsR = float(_obsR[(_obsR["stratum"] == "RASK")
                        & (_obsR["quantity"] == "regressor - representation (sd)")]["span"].iloc[0])
    _biasR = float(_SC[_SC["stratum"] == "RASK"]["sd_diff_under_equality"].iloc[0])
    add(d, "NshrinkRASKbias", f"{_biasR:+.3f}")
    add(d, "NshrinkRASKshare", f"{100 * abs(_biasR / _obsR):.0f}")
    add(d, "NshrinkTopShared", int(sb["shrink_top15_shared"]))
    add(d, "NshrinkTopSpreadRaw", f"{sb['shrink_top15_spread_raw_pp']:.1f}")
    add(d, "NshrinkTopSpreadShr", f"{sb['shrink_top15_spread_shrunk_pp']:.1f}")
    add(d, "NshrinkTopContraction", f"{sb['shrink_top15_contraction']:.2f}")

    hc = _json.loads((T / "heterogeneity_cr2_summary.json").read_text())
    add(d, "NhetCRIsqMin", f"{hc['cr2_i2_min']:.1f}")
    add(d, "NhetCRIsqMax", f"{hc['cr2_i2_max']:.1f}")
    add(d, "NhetCRIsqLoMin", f"{hc['cr2_i2_lo_min']:.1f}")
    add(d, "NhetCRIsqMinFactor", str(hc["cr2_i2_min_factor"]))
    add(d, "NhetCRUncorrMin", f"{hc['cr2_i2_uncorrected_min']:.1f}")
    add(d, "NhetCRUncorrMax", f"{hc['cr2_i2_uncorrected_max']:.1f}")
    add(d, "NhetCRPmax", f"{hc['cr2_p_max']:.4f}")
    add(d, "NhetCRNsig", int(hc["cr2_n_significant"]))
    add(d, "NhetCRNtests", int(hc["cr2_n_tests"]))
    add(d, "NhetCRNboth", int(hc["cr2_n_factors_both"]))
    add(d, "NhetCRSEmedian", f"{hc['cr2_se_ratio_median']:.2f}")
    add(d, "NhetCRSEmax", f"{hc['cr2_se_ratio_max']:.2f}")
    add(d, "NhetCRLeverage", f"{hc['cr2_worst_leverage']:.2f}")
    for _f, _tag in (("representation", "Repr"), ("regressor", "Regr"),
                     ("batch_size", "Batch"), ("acquisition", "Acq"),
                     ("initial_set_size", "Start")):
        add(d, f"NhetCRIsq{_tag}", f"{hc[f'cr2_i2_{_f}']:.1f}")
        add(d, f"NhetCRIsq{_tag}Lo", f"{hc[f'cr2_i2_{_f}_lo']:.1f}")
        add(d, f"NhetCRIsq{_tag}Hi", f"{hc[f'cr2_i2_{_f}_hi']:.1f}")
    _hcr = pd.read_csv(T / "heterogeneity_cr2.csv")
    _hm = _hcr[_hcr["outcome"] == "success_matched"].set_index("factor")
    add(d, "NhetCRIsqBatchMatched", f"{_hm.loc['batch size', 'i2_cr2']:.1f}")
    add(d, "NhetCRIsqBatchMatchedLo", f"{_hm.loc['batch size', 'i2_cr2_lo']:.1f}")
    add(d, "NhetCRIsqBatchMatchedHi", f"{_hm.loc['batch size', 'i2_cr2_hi']:.1f}")
    add(d, "NhetCRNbelow", int((_hcr["i2_cr2"] < 80).sum()))

    xo = _json.loads((T / "batch_crossover_summary.json").read_text())
    add(d, "NxoverPooled", f"{xo['xover_pooled']:.0f}")
    add(d, "NxoverMin", f"{xo['xover_min']:.0f}")
    add(d, "NxoverMax", f"{xo['xover_max']:.0f}")
    add(d, "NxoverNlibs", int(xo["xover_n_libs_changing"]))
    add(d, "NxoverLowBudget", int(xo["xover_low_budget"]))
    add(d, "NxoverHighBudget", int(xo["xover_high_budget"]))
    add(d, "NxoverDiffLow", f"{xo['xover_diff_low_pooled']:+.1f}")
    add(d, "NxoverDiffHigh", f"{xo['xover_diff_high_pooled']:+.1f}")
    _xc = pd.read_csv(T / "batch_crossover_curve.csv")
    _xp = pd.read_csv(T / "batch_crossover_points.csv").set_index("scope")
    for ds in S.DATASETS:
        add(d, f"Nxover{LIBTAG[ds]}", f"{_xp.loc[ds, 'crossover_assays']:.0f}")
        _lo = _xc[(_xc["scope"] == ds) & (_xc["budget"] == xo["xover_low_budget"])].iloc[0]
        _hi = _xc[(_xc["scope"] == ds) & (_xc["budget"] == xo["xover_high_budget"])].iloc[0]
        add(d, f"NxoverLow{LIBTAG[ds]}", f"{_lo.diff_pp:+.1f}")
        add(d, f"NxoverHigh{LIBTAG[ds]}", f"{_hi.diff_pp:+.1f}")
    _pool_lo = _xc[(_xc["scope"] == "pooled") & (_xc["budget"] == xo["xover_low_budget"])].iloc[0]
    _pool_hi = _xc[(_xc["scope"] == "pooled") & (_xc["budget"] == xo["xover_high_budget"])].iloc[0]
    add(d, "NxoverCIlow", f"{_pool_lo.ci_lo:.1f} to {_pool_lo.ci_hi:.1f}")
    add(d, "NxoverCIhigh", f"{_pool_hi.ci_lo:.1f} to {_pool_hi.ci_hi:.1f}")
    add(d, "NxoverNsig", int(_xc[(_xc["scope"] != "pooled")]["excludes_zero"].sum()))
    add(d, "NxoverNcells", int((_xc["scope"] != "pooled").sum()))

    _pp = pd.read_csv(T / "pooling_paired_tests.csv")
    _ps = _pp[(_pp["family"] == "slae") & (_pp["contrast"] == "site vs global")]
    for r in _ps.itertuples():
        add(d, f"NpoolSlaeSite{LIBTAG[r.dataset]}", f"{r.diff_pp:+.1f}")
    _pd_ = _pp[(_pp["family"] == "slae") & (_pp["contrast"] == "delta vs global")
               & (_pp["dataset"] == "PHOT")].iloc[0]
    add(d, "NpoolSlaeDeltaPHOT", f"{_pd_.diff_pp:+.1f}")
    add(d, "NpoolNfamilies", int(_pp["family"].nunique()))
    _ed = pd.read_csv(T / "embedding_dimensions.csv")
    add(d, "NdimKnown", int(_ed.groupby("embedding")["n_features"].median().notna().sum()))

    add(d, "NseedPoolFrac", int(cov["seed_pool_frac"]))
    add(d, "NseedReproMatch", cov["seed_repro_n_match"])
    add(d, "NseedReproCells", cov["seed_repro_n_cells"])
    _dc = pd.read_csv(T / "ddg_coverage_by_library.csv").set_index("dataset")
    _dm = pd.read_csv(T / "ddg_coverage_by_mutation_count.csv")
    for ds in S.DATASETS:
        add(d, f"Nraw{LIBTAG[ds]}", int(_dc.loc[ds, "n_variants"]))
        add(d, f"NremovedTotal{LIBTAG[ds]}", int(_dc.loc[ds, "n_removed_by_filter"]))
        _s = _dm[(_dm["dataset"] == ds) & (_dm["n_mut"] == 1)]
        add(d, f"NddgScoredPctSingle{LIBTAG[ds]}",
            _pct(100 * _s["n_scored"].sum() / max(_s["n"].sum(), 1)))
    _pg = pd.read_csv(S.ROOT / "Data" / "esm1v_proteingym_reference.csv").set_index("dataset")
    for ds in S.DATASETS:
        add(d, f"NzsPG{LIBTAG[ds]}", f"{_pg.loc[ds, 'proteingym_esm1v_single']:.3f}")
        add(d, f"NzsPGens{LIBTAG[ds]}", f"{_pg.loc[ds, 'proteingym_esm1v_ensemble']:.3f}")
        add(d, f"NpgMutants{LIBTAG[ds]}", int(_pg.loc[ds, "dms_total_number_mutants"]))

    add(d, "NddgScoredPctMin", _pct(cov["ddg_frac_scored_min"]))
    add(d, "NddgScoredPctMax", _pct(cov["ddg_frac_scored_max"]))
    add(d, "NddgPhotMultiUnscored", cov["ddg_phot_multi_unscored"])
    add(d, "NddgPhotUnscoredPct", _pct(100 - cov["ddg_frac_scored_PHOT"]))
    _pm = _dm[(_dm["dataset"] == "PHOT") & (_dm["n_mut"] > 1)]
    add(d, "NddgPhotMultiPct", _pct(100 * _pm["n"].sum() / int(_dc.loc["PHOT", "n_variants"])))
    add(d, "NddgPhotUnscoredN",
        int(_dc.loc["PHOT", "n_variants"] - _dc.loc["PHOT", "n_scored"]))
    add(d, "NseedTiedPctMax", cov["seed_frac_tied_max"])
    add(d, "NseedTiedPctMin", cov["seed_frac_tied_min"])
    add(d, "NstartFracMaxPooled", cov["start_frac_libmax_pooled"])

    add(d, "Nrepr", len(S.EMBEDDINGS))
    add(d, "Nregr", len(S.MODELS))
    add(d, "Ncombos", len(S.EMBEDDINGS) * len(S.MODELS))
    add(d, "Nlibs", len(S.DATASETS))
    add(d, "Nseeds", len(S.SEEDS))
    add(d, "NmaxCycles", S.MAX_CYCLES)

    add(d, "NccFactorMarginalMax", b["cc_factor_marginal_max_pp"])
    add(d, "NccWorstShift", round(b["cc_worst_shift_pp"], 1))
    add(d, "NccWorstCell", b["cc_worst_cell_n"])
    G = int(b["db_batch_clusters"])
    add(d, "NdbBatchClusters", G)
    add(d, "NdbNcontrasts", b["db_n_contrasts"])
    add(d, "NdbSignFloor", f"{2 / 2 ** G:.4f}")
    add(d, "NdbMaxWildP", (f"{b['db_max_wild_p_where_boot_excludes0']:.4f}"
                           if b["db_max_wild_p_where_boot_excludes0"] > 0 else "0.0001"))
    add(d, "NdbMaxSignP", f"{b['db_max_signflip_p_where_boot_excludes0']:.4f}")
    for k, v in (("NtuneTrials", "tune_trials"), ("NtuneDimMin", "tune_dim_min"),
                 ("NtuneDimMax", "tune_dim_max"), ("NtuneTpdMin", "tune_tpd_min"),
                 ("NtuneNwell", "tune_n_well"),
                 ("NtuneContrastFull", "tune_contrast_full"),
                 ("NtuneContrastRestricted", "tune_contrast_restricted"),
                 ("NtuneContrastRestrictedLo", "tune_contrast_restricted_lo"),
                 ("NtuneContrastRestrictedHi", "tune_contrast_restricted_hi"),
                 ("NtuneContrastStripped", "tune_contrast_stripped"),
                 ("NtuneDimSharePct", "tune_dim_share_pct")):
        add(d, k, b[v])
    add(d, "NtuneWellList", ", ".join(
        S.MODEL_LABEL.get(m.strip(), m.strip())
        for m in str(b["tune_well_list"]).split(",")))
    for lib, tag in (("GFP", "GFP"), ("PHOT", "PHOT"), ("RASK", "RASK"),
                     ("YAP1", "YAPone")):
        add(d, f"NnoiseGap{tag}", f"{b[f'noise_gap_{lib}']:.4f}")
        add(d, f"NnoiseFracAtTwo{tag}", b[f"noise_frac_at2_{lib}"])
        add(d, f"NnoiseArgmax{tag}", b[f"noise_argmax_stable_{lib}"])
        if f"noise_sigmastar_{lib}" in b:
            add(d, f"NnoiseSigmastar{tag}", f"{b[f'noise_sigmastar_{lib}']:.3f}")
    add(d, "NnoiseR", b["noise_R"])
    for k, v in (("NcvdMinDeltaEDeut", "cvd_min_deltaE_deut"),
                 ("NcvdMinDeltaEProt", "cvd_min_deltaE_prot"),
                 ("NcvdMinLumGap", "cvd_min_lum_gap"),
                 ("NcvdNfigures", "cvd_n_figures")):
        add(d, k, b[v])
    for k, v in (("NdiffOrderGuided", "diff_order_guided"),
                 ("NdiffOrderRandom", "diff_order_random"),
                 ("NdiffOrderDensity", "diff_order_density"),
                 ("NdiffRhoRandomDensity", "diff_rho_random_density"),
                 ("NdiffRhoGreedyDensity", "diff_rho_greedy_density")):
        add(d, k, b[v])
    for tag in ("GFP", "PHOT", "RASK", "YAPone"):
        add(d, f"NdiffGreedy{tag}", b[f"diff_greedy_{tag}"])
        add(d, f"NdiffGuided{tag}", b[f"diff_guided_{tag}"])

    _arm_map = {
        "NepsPhotEi": "eps_phot_ei", "NepsPhotEps": "eps_phot_eps",
        "NepsPhotEpsLo": "eps_phot_eps_lo", "NepsPhotEpsHi": "eps_phot_eps_hi",
        "NepsPhotEiVsEps": "eps_phot_ei_vs_eps",
        "NepsPhotEiVsEpsLo": "eps_phot_ei_vs_eps_lo",
        "NepsPhotEiVsEpsHi": "eps_phot_ei_vs_eps_hi",
        "NepsPooledEps": "eps_pooled_eps", "NepsPooledEpsLo": "eps_pooled_eps_lo",
        "NepsPooledEpsHi": "eps_pooled_eps_hi", "NepsPooledEi": "eps_pooled_ei",
        "NepsNruns": "eps_n_runs", "NepsEpsilon": "eps_epsilon",
        "NepsNrepr": "eps_n_repr", "NepsNregr": "eps_n_regr",
        "NepsGfpEps": "eps_gfp_eps", "NepsGfpEpsLo": "eps_gfp_eps_lo",
        "NepsGfpEpsHi": "eps_gfp_eps_hi", "NepsGfpEi": "eps_gfp_ei",
        "NepsPhotEiLo": "eps_phot_ei_lo", "NepsPhotEiHi": "eps_phot_ei_hi",
        "NepsPhotEiP": "eps_phot_ei_p", "NepsPhotClusters": "eps_phot_clusters",
        "NdensityPhotUnfilt": "phu_density_unfiltered",
        "NepsNlibsPos": "eps_n_libs_eps_positive",
        "NepsNlibsNeg": "eps_n_libs_eps_negative",
        "NepsShareOfEi": "eps_share_of_ei",
        "NphuNruns": "phu_n_runs", "NphuLibFiltered": "phu_lib_filtered",
        "NphuLibUnfiltered": "phu_lib_unfiltered",
        "NphuSuccFiltered": "phu_succ_filtered",
        "NphuSuccUnfiltered": "phu_succ_unfiltered",
        "NphuDiff": "phu_diff", "NphuDiffLo": "phu_diff_lo", "NphuDiffHi": "phu_diff_hi",
        "NphuEiFiltered": "phu_ei_filtered", "NphuEiFilteredLo": "phu_ei_filtered_lo",
        "NphuEiFilteredHi": "phu_ei_filtered_hi",
        "NphuEiUnfiltered": "phu_ei_unfiltered",
        "NphuEiUnfilteredLo": "phu_ei_unfiltered_lo",
        "NphuEiUnfilteredHi": "phu_ei_unfiltered_hi",
        "NyoneSortNruns": "y1s_n_runs", "NyoneSortReleased": "y1s_succ_released",
        "NyoneSortStable": "y1s_succ_stable", "NyoneSortDiff": "y1s_diff",
        "NyoneSortDiffLo": "y1s_diff_lo", "NyoneSortDiffHi": "y1s_diff_hi",
        "NyoneSortGreedy": "y1s_greedy", "NyoneSortGreedyLo": "y1s_greedy_lo",
        "NyoneSortGreedyHi": "y1s_greedy_hi",
        "NyoneSortEi": "y1s_ei", "NyoneSortEiLo": "y1s_ei_lo",
        "NyoneSortEiHi": "y1s_ei_hi",
    }
    for macro, key in _arm_map.items():
        if key in b:
            add(d, macro, b[key])
    if "y1s_greedy" in b:
        add(d, "NyoneSortGreedyAbs", abs(b["y1s_greedy"]))
    return d


TWO_SIG = {"NcostRatio", "NcostRatioCheap", "NcostRatioTop", "NcensorTau", "NmdeSE", "NseedRangeMedian",
           "NglmmGeeCorr", "NglmmGeeSEratio", "NlodoRhoMin", "NkendallW"}


def fmt(v) -> str:
    if isinstance(v, str):
        return v
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    v = float(v)
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    if abs(v) >= 100:
        return f"{v:.1f}"
    if abs(v) >= 10:
        return f"{v:.1f}"
    if abs(v) >= 1:
        return f"{v:.2f}"
    if abs(v) >= 0.01:
        return f"{v:.3f}"
    return f"{v:.4f}"


def main() -> int:
    """main.
    
    Notes:
        - two significant figures, but never in exponent form: a cost ratio reads as
        - numbers.json, so the .tex files must be the last thing written or every run
          leaves
    """
    d = collect()
    lines = ["% GENERATED BY analysis/12_inject_numbers.py -- DO NOT EDIT.",
             "% Every result quantity in the manuscript is a macro defined here.",
             "% Regenerate with: make -C analysis tables && python3 analysis/12_inject_numbers.py",
             ""]
    for k, v in sorted(d.items()):
        if not re.fullmatch(r"[A-Za-z]+", k):
            raise ValueError(f"macro name not alphabetic: {k}")
        if k in TWO_SIG and isinstance(v, (int, float)) and not isinstance(v, bool):
            _f = float(v)
            _r = float(f"{_f:.2g}")
            v = f"{_r:,.0f}" if abs(_r) >= 10 else f"{_r:g}"
        lines.append(f"\\newcommand{{\\{k}}}{{{fmt(v)}}}")
    txt = "\n".join(lines) + "\n"
    S.write_numbers(population="block", update={"n_injected_macros": len(d)})
    for p in (OUT, OUT_SI, OUT_PRE):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt)
    print(f"wrote {len(d)} macros -> " + ", ".join(
        str(p.relative_to(S.ROOT)) for p in (OUT, OUT_SI, OUT_PRE)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
