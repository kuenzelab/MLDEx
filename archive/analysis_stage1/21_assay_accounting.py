#!/usr/bin/env python3
# MLDEx - B.1 --- the stopping rule as a confound, and the contrasts that survive it
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""B.1 --- the stopping rule as a confound, and the contrasts that survive it.

Runs terminate on success, on a plateau of ten idle cycles, on the cycle cap, or on a
wall-clock limit. All four are defined in cycles. A cycle costs n_gain assays, so two arms
that ran for the same number of cycles did not spend the same number of measurements, and
an arm that plateaus early spends fewer than one that runs long. Every contrast reported in
cycles therefore mixes the effect under test with the measurement budget it consumed.

  B.1.1  assay accounting: what each library and policy actually spent (Table S21).
  B.1.2  acquisition contrast at a matched, reachable assay budget.
  B.1.3  batch-size contrast with the plateau removed, stratified by the starting-set
         quality established in 20_starting_set_audit.py, and reported alongside the
         number of model updates each arm bought with its budget.
  B.1.4  what the random arm establishes once its budget is priced.

Success at a budget is read off the per-cycle trajectory rather than the run summary: a run
counts as successful at B assays if it revealed a variant at or above target within its
first floor(B / n_gain) cycles. That is a re-scoring of the existing log, not a re-run.

No new simulation. Reads results/derived/{runs,cycles}.parquet.
"""

from __future__ import annotations

import json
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
DERIVED = S.ROOT / "results" / "derived"
CLUSTER = ["dataset", "n_start", "n_gain", "seed"]
RNG = np.random.default_rng(20260729)
NBOOT = 2000


def _load():
    r = pd.read_parquet(DERIVED / "runs.parquet")
    r = r[r["n_start"] <= S.PRIMARY_NSTART_MAX]
    c = pd.read_parquet(DERIVED / "cycles.parquet",
                        columns=["run_id", "cycle", "best_known_after",
                                 "best_known_before"])
    return r, c


def _success_by_cycle(r: pd.DataFrame, c: pd.DataFrame) -> pd.DataFrame:
    """First cycle at which each run reached its target (NaN if never).
    
    Notes:
        - assays consumed: the starting set plus one batch per completed cycle
    """
    m = c.merge(r[["run_id", "target"]], on="run_id", how="inner")
    hit = (m[m["best_known_after"] >= m["target"]]
           .groupby("run_id")["cycle"].min().rename("hit_cycle"))
    out = r.merge(hit, on="run_id", how="left")
    out["assays_used"] = out["n_start"] + out["n_gain"] * out["n_cycles_completed"]
    out["assays_to_success"] = np.where(
        out["hit_cycle"].notna(), out["n_start"] + out["n_gain"] * out["hit_cycle"], np.nan)
    return out


def _boot_diff(a: pd.DataFrame, b: pd.DataFrame, key: str,
               on: list[str] | None = None) -> tuple[float, float, float]:
    """Cluster bootstrap of a paired difference in success proportion, in pp.

    `on` is the pairing unit. It must EXCLUDE the factor being contrasted, or the join is
    empty: pairing a batch-size contrast on a key that contains n_gain matches nothing.
    """
    on = CLUSTER if on is None else on
    ka = a.groupby(on, observed=True)[key].mean()
    kb = b.groupby(on, observed=True)[key].mean()
    j = pd.concat([ka.rename("a"), kb.rename("b")], axis=1).dropna()
    if len(j) < 3:
        return np.nan, np.nan, np.nan
    d = (j["a"] - j["b"]).to_numpy()
    draws = np.array([d[RNG.integers(0, len(d), len(d))].mean() for _ in range(NBOOT)])
    return 100 * d.mean(), 100 * np.percentile(draws, 2.5), 100 * np.percentile(draws, 97.5)


def b11_accounting(d: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """b11_accounting.
    
    Notes:
        - the ratio that makes the confound concrete
    """
    print("\n[B.1.1] assay accounting")
    g = (d.groupby(["dataset", "acquisition"], observed=True)
         .agg(n_runs=("run_id", "size"),
              median_cycles=("n_cycles_completed", "median"),
              median_assays=("assays_used", "median"),
              total_assays=("assays_used", "sum"),
              mean_assays=("assays_used", "mean"),
              success=("success", "mean"),
              median_assays_to_success=("assays_to_success", "median"))
         .reset_index())
    for ds in S.DATASET_ORDER:
        s = g[g["dataset"] == ds]
        print(f"  {ds:5s} " + "  ".join(
            f"{r.acquisition:6s} cyc={r.median_cycles:4.0f} assays={r.median_assays:6.0f}"
            for r in s.itertuples()))
    piv = g.pivot(index="dataset", columns="acquisition", values="median_assays")
    macros = {}
    for ds in S.DATASETS:
        macros[f"assay_median_greedy_{ds}"] = int(piv.loc[ds, "greedy"])
        macros[f"assay_median_ei_{ds}"] = int(piv.loc[ds, "ei"])
        macros[f"assay_ratio_ei_greedy_{ds}"] = round(
            float(piv.loc[ds, "ei"] / piv.loc[ds, "greedy"]), 2)
    macros["assay_ratio_max"] = round(float((piv["ei"] / piv["greedy"]).max()), 2)
    macros["assay_total_millions"] = round(float(d["assays_used"].sum()) / 1e6, 1)
    return g, macros


def b12_acquisition_matched(d: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Greedy vs EI at a matched acquisition budget, measured from the trajectory.

    The budget is expressed as assays acquired beyond the starting set, so it is the same
    quantity for every n_start, and it is capped at 400 because n_gain = 10 reaches only
    400 within the 40-cycle limit. Taking instead the smallest budget every run reaches
    would give ~10 acquired assays, at which nothing has succeeded on any library: that is
    a floor, not a matched comparison.

    A run that stopped before the budget without succeeding is censored: the log does not
    say whether it would have succeeded later. Both conventions are reported --- censored
    counted as failures, which is conservative and is what the run summary does, and
    censored excluded, which changes the population. The censored fraction is reported so
    the reader can see how much the two can differ.
    
    Notes:
        - as reported, i.e. at whatever budget each run happened to spend
    """
    print("\n[B.1.2] acquisition at matched acquisition budget")
    rows, macros = [], {}
    for ds in S.DATASETS:
        s = d[d["dataset"] == ds]
        for budget in (100, 200, 400):
            acquired_to_success = s["assays_to_success"] - s["n_start"]
            acquired_used = s["assays_used"] - s["n_start"]
            win = (acquired_to_success <= budget).fillna(False).astype(float)
            censored = (acquired_to_success.isna()) & (acquired_used < budget)
            t = s.assign(win=win, censored=censored)
            for conv, sub in [("censored_as_failure", t),
                              ("censored_excluded", t[~t["censored"]])]:
                gr = sub[sub["acquisition"] == "greedy"]
                ei = sub[sub["acquisition"] == "ei"]
                diff, lo, hi = _boot_diff(ei, gr, "win")
                rows.append({"dataset": ds, "budget_acquired": budget, "convention": conv,
                             "greedy": 100 * gr["win"].mean(), "ei": 100 * ei["win"].mean(),
                             "diff_pp": diff, "lo": lo, "hi": hi,
                             "frac_censored": float(t["censored"].mean()),
                             "crosses_zero": bool(lo <= 0 <= hi)})
        gr = s[s["acquisition"] == "greedy"].assign(win=lambda x: x["success"].astype(float))
        ei = s[s["acquisition"] == "ei"].assign(win=lambda x: x["success"].astype(float))
        diff, lo, hi = _boot_diff(ei, gr, "win")
        rows.append({"dataset": ds, "budget_acquired": np.nan, "convention": "as_reported",
                     "greedy": 100 * gr["win"].mean(), "ei": 100 * ei["win"].mean(),
                     "diff_pp": diff, "lo": lo, "hi": hi, "frac_censored": np.nan,
                     "crosses_zero": bool(lo <= 0 <= hi)})
        A_ = pd.DataFrame([x for x in rows if x["dataset"] == ds])
        rep = A_[A_["convention"] == "as_reported"].iloc[0]
        m4 = A_[(A_["budget_acquired"] == 400)
                & (A_["convention"] == "censored_as_failure")].iloc[0]
        flip = np.sign(rep["diff_pp"]) != np.sign(m4["diff_pp"])
        print(f"  {ds:5s} as reported EI-greedy={rep['diff_pp']:+6.2f}pp  |  "
              f"at 400 acquired: {m4['diff_pp']:+6.2f}pp "
              f"[{m4['lo']:+.2f},{m4['hi']:+.2f}] "
              f"censored={100*m4['frac_censored']:4.1f}%"
              f"{'   SIGN FLIPS' if flip else ('   survives' if not m4['crosses_zero'] else '   loses significance')}")
    A = pd.DataFrame(rows)
    for ds in S.DATASETS:
        sel = A[(A["dataset"] == ds) & (A["budget_acquired"] == 400)
                & (A["convention"] == "censored_as_failure")].iloc[0]
        rep = A[(A["dataset"] == ds) & (A["convention"] == "as_reported")].iloc[0]
        macros[f"acq_matched_diff_{ds}"] = round(float(sel["diff_pp"]), 2)
        macros[f"acq_matched_lo_{ds}"] = round(float(sel["lo"]), 2)
        macros[f"acq_matched_hi_{ds}"] = round(float(sel["hi"]), 2)
        macros[f"acq_reported_diff_{ds}"] = round(float(rep["diff_pp"]), 2)
        macros[f"acq_censored_pct_{ds}"] = round(100 * float(sel["frac_censored"]), 1)
        macros[f"acq_matched_survives_{ds}"] = bool(
            np.sign(sel["diff_pp"]) == np.sign(rep["diff_pp"]) and not sel["crosses_zero"])
    return A, macros


def b13_batch_matched(d: pd.DataFrame, c: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Batch size at matched assays, with the plateau removed, and the retrain count.

    The plateau is what makes a cycle-defined stopping rule bite unevenly: at n_start+400
    the n_gain = 10 arm has completed 40 cycles and has had 40 chances to trip a ten-idle
    plateau, while the n_gain = 100 arm has completed 4 and cannot trip it at all. Scoring
    success at a fixed assay count from the trajectory removes the rule from the contrast.
    
    Notes:
        - matched budget: n_start + 400 assays, reachable by every batch size
        - model updates bought with those 400 assays: one refit per cycle
        - the headline contrast: smallest vs largest batch at the matched budget
        - best_known_BEFORE cycle 1 is the starting set. best_known_after already
          includes the
        - first acquired batch, whose size is the factor under test, so stratifying on
          it would
    """
    print("\n[B.1.3] batch size at matched assays, plateau removed")
    rows, macros = [], {}
    d = d.copy()
    d["win400"] = (d["assays_to_success"] <= d["n_start"] + 400).astype(float)
    d["retrains400"] = np.minimum(400 // d["n_gain"], d["n_cycles_completed"])
    for ds in S.DATASET_ORDER:
        s = d[d["dataset"] == ds]
        for ng in sorted(s["n_gain"].unique()):
            t = s[s["n_gain"] == ng]
            rows.append({"dataset": ds, "n_gain": int(ng), "n_runs": len(t),
                         "success_as_reported": 100 * t["success"].mean(),
                         "success_at_400": 100 * t["win400"].mean(),
                         "median_retrains_at_400": float(t["retrains400"].median()),
                         "entitled_retrains_at_400": int(400 // ng),
                         "median_cycles": float(t["n_cycles_completed"].median()),
                         "median_assays": float(t["assays_used"].median())})
        p = pd.DataFrame([r for r in rows if r["dataset"] == ds])
        print(f"  {ds:5s} success at n_start+400: " + "  ".join(
            f"g{int(r.n_gain)}={r.success_at_400:5.1f}%(x{int(r.median_retrains_at_400)})"
            for r in p.itertuples()))
    B = pd.DataFrame(rows)
    for ds in S.DATASETS:
        s = d[d["dataset"] == ds]
        lo_, hi_ = s[s["n_gain"] == 10], s[s["n_gain"] == 100]
        diff, l, h = _boot_diff(lo_, hi_, "win400", on=["dataset", "n_start", "seed"])
        macros[f"batch_matched_diff_{ds}"] = round(float(diff), 2)
        macros[f"batch_matched_lo_{ds}"] = round(float(l), 2)
        macros[f"batch_matched_hi_{ds}"] = round(float(h), 2)
        macros[f"batch_retrain_ratio_{ds}"] = int(
            lo_["retrains400"].median() / max(hi_["retrains400"].median(), 1))
    strat = []
    c1 = c[c["cycle"] == 1][["run_id", "best_known_before"]]
    st = d.merge(c1, on="run_id", how="left")
    st["gap_pp"] = 100 * (st["target"] - st["best_known_before"])
    for ds in S.DATASET_ORDER:
        s = st[st["dataset"] == ds]
        med = s["gap_pp"].median()
        for lab, sub in [("near", s[s["gap_pp"] <= med]), ("far", s[s["gap_pp"] > med])]:
            lo_, hi_ = sub[sub["n_gain"] == 10], sub[sub["n_gain"] == 100]
            if len(lo_) < 30 or len(hi_) < 30:
                continue
            diff, l, h = _boot_diff(lo_, hi_, "win400",
                                    on=["dataset", "n_start", "seed"])
            strat.append({"dataset": ds, "stratum": lab, "median_gap_pp": float(med),
                          "n_runs": len(sub), "diff_pp": diff, "lo": l, "hi": h})
    return B, pd.DataFrame(strat), macros


def b14_random_null(d: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """What the random arm establishes, priced at the budget it actually spent.

    Only the ACQUIRED variants are random draws. The starting set comes from the seed pool,
    which excludes every variant at or above the target by construction, so it can contain
    no target and must not be counted as part of the draw. The null is hypergeometric over
    n = assays acquired from a remainder of N - n_start containing all K targets, evaluated
    at the assays the arm actually spent rather than at the full cycle budget, since the arm
    is truncated by the same plateau rule as every other.
    """
    print("\n[B.1.4] random arm against its hypergeometric null")
    from scipy.special import gammaln
    rows, macros = [], {}
    lp = pd.read_csv(T / "library_properties.csv").set_index("dataset")
    r = d[d["acquisition"] == "random"]
    for ds in S.DATASET_ORDER:
        s = r[r["dataset"] == ds]
        N = int(s["n_library"].iloc[0])
        K = int(lp.loc[ds, "n_target_variants_total"]
                - lp.loc[ds, "n_target_variants_removed_by_filter"])
        def hyper(n, ns):
            """P(at least one of K targets in n draws from the N - ns remaining)."""
            M = N - ns
            n = int(min(n, M - K))
            if n <= 0 or K <= 0:
                return 0.0
            return 1.0 - float(np.exp(gammaln(M - K + 1) - gammaln(M - K - n + 1)
                                      - gammaln(M + 1) + gammaln(M - n + 1)))

        for (ns, ng), t in s.groupby(["n_start", "n_gain"], observed=True):
            spent = float((t["assays_used"] - t["n_start"]).median())
            full = float(S.MAX_CYCLES * ng)
            rows.append({"dataset": ds, "n_start": int(ns), "n_gain": int(ng),
                         "n_targets": K, "n_library": N,
                         "observed": 100 * t["success"].mean(),
                         "median_acquired": spent,
                         "null_at_spent": 100 * hyper(spent, ns),
                         "full_budget_acquired": full,
                         "null_at_full_budget": 100 * hyper(full, ns)})
        p = pd.DataFrame([x for x in rows if x["dataset"] == ds])
        agg = p.groupby("n_gain")[["observed", "null_at_spent", "null_at_full_budget"]].mean()
        print(f"  {ds:5s} " + "  ".join(
            f"g{int(i)}: obs={v.observed:5.1f}% null@spent={v.null_at_spent:5.1f}% "
            f"null@full={v.null_at_full_budget:5.1f}%" for i, v in agg.iterrows()))

    R = pd.DataFrame(rows)
    macros["random_null_max_abs_dev_spent"] = round(
        float((R["observed"] - R["null_at_spent"]).abs().max()), 2)
    macros["random_null_max_abs_dev_full"] = round(
        float((R["observed"] - R["null_at_full_budget"]).abs().max()), 2)
    return R, macros



def b41_batch_resolution(d: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """B.4.1 --- resolution and materiality for the within-library batch family.

    The design's headline resolution of 9.14 pp is the median cluster-bootstrap SE of a
    paired difference among the top-15 COMBINATIONS: 192 clusters, 105 comparisons. The
    within-library batch contrast is a different family --- 12 pairing clusters
    (n_start x seed) per library, 6 comparisons --- and inherits none of that bound.

    Three small-sample corrections are applied, because at G = 12 the usual asymptotics are
    not close:

      CR2.  For a paired difference the cluster-robust CR2 estimator reduces exactly to the
            unbiased sample SE of the per-cluster differences, sd(d, ddof=1) / sqrt(G). The
            nonparametric cluster bootstrap used elsewhere in this paper is downward biased
            at this G and is reported alongside for comparison, not used.

      t(G-1). Normal quantiles understate the MDE by about 10% at G = 12. The MDE uses
            t(11) quantiles: (t_{.975,11} + t_{.80,11}) = 3.08 against 2.80 for the normal.

      Exact sign-flip. With 12 clusters the randomisation distribution of the paired mean
            under H0 has 2^12 = 4096 members and is enumerated exactly, so the p-value is
            exact rather than bootstrap-approximate.

    Detectability and materiality are reported separately. A difference can clear the MDE
    and still be too small to act on: the pre-registered margin of 5 pp is the value below
    which a difference would not change a practitioner's choice of configuration, and it is
    quoted beside every MDE so the two are never conflated.
    
    Notes:
        - exact sign-flip randomisation test, all 2^G sign patterns
    """
    print("\n[B.4.1] resolution and materiality, within-library batch family")
    rows, macros = [], {}
    pair_on = ["dataset", "n_start", "seed"]
    MATERIAL_PP = 5.0
    for ds in S.DATASET_ORDER:
        s = d[d["dataset"] == ds]
        ses, het = [], None
        levels = sorted(s["n_gain"].unique())
        for i in range(len(levels)):
            for j in range(i + 1, len(levels)):
                a = s[s["n_gain"] == levels[i]]
                b = s[s["n_gain"] == levels[j]]
                ka = a.groupby(pair_on, observed=True)["win400"].mean()
                kb = b.groupby(pair_on, observed=True)["win400"].mean()
                jn = pd.concat([ka.rename("a"), kb.rename("b")], axis=1).dropna()
                dd = 100 * (jn["a"] - jn["b"]).to_numpy()
                G = len(dd)
                se_cr2 = float(dd.std(ddof=1) / np.sqrt(G))
                se_boot = float(np.array([dd[RNG.integers(0, G, G)].mean()
                                          for _ in range(NBOOT)]).std())
                signs = 1 - 2 * ((np.arange(2 ** G)[:, None] >> np.arange(G)) & 1)
                null = (signs * dd).mean(1)
                pval = float((np.abs(null) >= abs(dd.mean()) - 1e-12).mean())
                ses.append(se_cr2)
                if levels[i] == 10 and levels[j] == 100:
                    k = jn.reset_index()
                    k["diff"] = dd
                    het = {"sd_across_clusters": float(k["diff"].std(ddof=1)),
                           "sd_between_nstart":
                               float(k.groupby("n_start")["diff"].mean().std(ddof=1)),
                           "sd_between_seed":
                               float(k.groupby("seed")["diff"].mean().std(ddof=1))}
                rows.append({"dataset": ds, "n_gain_a": int(levels[i]),
                             "n_gain_b": int(levels[j]), "n_clusters": G,
                             "diff_pp": float(dd.mean()), "se_cr2_pp": se_cr2,
                             "se_bootstrap_pp": se_boot, "signflip_p": pval})
        G = int(rows[-1]["n_clusters"])
        tcrit = sps.t.ppf(0.975, G - 1) + sps.t.ppf(0.80, G - 1)
        zcrit = sps.norm.ppf(0.975) + sps.norm.ppf(0.80)
        med = float(np.median(ses))
        mde_t, mde_z = tcrit * med, zcrit * med
        macros[f"batch_mde_{ds}"] = round(mde_t, 2)
        macros[f"batch_mde_normal_{ds}"] = round(mde_z, 2)
        macros[f"batch_se_{ds}"] = round(med, 2)
        macros[f"batch_het_sd_{ds}"] = round(het["sd_across_clusters"], 2)
        macros[f"batch_het_nstart_{ds}"] = round(het["sd_between_nstart"], 2)
        macros[f"batch_het_seed_{ds}"] = round(het["sd_between_seed"], 2)
        print(f"  {ds:5s} G={G:2d}  CR2 SE={med:5.2f} pp  MDE t({G-1})={mde_t:5.2f} pp "
              f"(normal would give {mde_z:5.2f})  "
              f"cluster SD of the 10-100 contrast={het['sd_across_clusters']:6.2f} "
              f"(between n_start {het['sd_between_nstart']:5.2f}, "
              f"between seed {het['sd_between_seed']:5.2f})")
    R = pd.DataFrame(rows)
    R["mde_pp"] = R["dataset"].map({k: macros[f"batch_mde_{k}"] for k in S.DATASETS})
    R["resolvable"] = R["diff_pp"].abs() >= R["mde_pp"]
    R["material"] = R["diff_pp"].abs() >= MATERIAL_PP
    macros["batch_mde_max"] = round(max(macros[f"batch_mde_{k}"] for k in S.DATASETS), 2)
    macros["batch_mde_min"] = round(min(macros[f"batch_mde_{k}"] for k in S.DATASETS), 2)
    macros["batch_material_pp"] = MATERIAL_PP
    print(f"\n  detectability vs materiality (pre-registered margin {MATERIAL_PP:.0f} pp):")
    for ds in S.DATASETS:
        r = R[(R["dataset"] == ds) & (R["n_gain_a"] == 10) & (R["n_gain_b"] == 100)].iloc[0]
        macros[f"batch_ten_hundred_resolvable_{ds}"] = bool(r["resolvable"])
        macros[f"batch_ten_hundred_material_{ds}"] = bool(r["material"])
        macros[f"batch_ten_hundred_p_{ds}"] = float(r["signflip_p"])
        verdict = ("resolved and material" if r["resolvable"] and r["material"] else
                   "resolved but immaterial" if r["resolvable"] else
                   "not resolved")
        print(f"    {ds:5s} 10 vs 100 = {r['diff_pp']:+7.2f} pp   MDE {r['mde_pp']:5.2f}   "
              f"exact p={r['signflip_p']:.4f}   -> {verdict}")
    return R, macros


def b12_censoring_by_arm(d: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """B.1.2 --- is the matched-budget contrast computed on differently thinned arms?

    A run censored at the budget stopped early without succeeding and is counted as a
    failure. If one policy censors more than the other, the two arms are not thinned
    equally and the contrast is between populations of different composition.
    """
    print("\n[B.1.2c] censoring at the matched budget, by library and policy")
    rows, macros = [], {}
    acq_to_success = d["assays_to_success"] - d["n_start"]
    acq_used = d["assays_used"] - d["n_start"]
    t = d.assign(cens=((acq_to_success.isna()) & (acq_used < 400)).astype(float))
    for ds in S.DATASET_ORDER:
        s = t[t["dataset"] == ds]
        g = s.groupby("acquisition", observed=True)["cens"].mean() * 100
        rows.append({"dataset": ds, **{f"censored_{k}_pct": float(v) for k, v in g.items()},
                     "greedy_minus_ei_pp": float(g.get("greedy", np.nan)
                                                 - g.get("ei", np.nan))})
        print(f"  {ds:5s} greedy={g.get('greedy', float('nan')):5.1f}%  "
              f"ei={g.get('ei', float('nan')):5.1f}%  "
              f"random={g.get('random', float('nan')):5.1f}%  "
              f"greedy-EI={rows[-1]['greedy_minus_ei_pp']:+5.1f} pp")
    C = pd.DataFrame(rows)
    macros["cens_greedy_minus_ei_PHOT"] = round(
        float(C[C["dataset"] == "PHOT"]["greedy_minus_ei_pp"].iloc[0]), 1)
    macros["cens_greedy_minus_ei_absmax"] = round(
        float(C["greedy_minus_ei_pp"].abs().max()), 1)
    return C, macros


def main() -> None:
    r, c = _load()
    d = _success_by_cycle(r, c)
    print(f"B.1 on {len(d):,} runs of the balanced block")

    G, m1 = b11_accounting(d)
    A, m2 = b12_acquisition_matched(d)
    B, St, m3 = b13_batch_matched(d, c)
    R, m4 = b14_random_null(d)
    d["win400"] = ((d["assays_to_success"] - d["n_start"]) <= 400).fillna(False).astype(float)
    Q, m5 = b41_batch_resolution(d)
    C, m6 = b12_censoring_by_arm(d)

    G.to_csv(T / "assay_accounting.csv", index=False)
    A.to_csv(T / "acquisition_matched_budget.csv", index=False)
    B.to_csv(T / "batch_matched_budget.csv", index=False)
    St.to_csv(T / "batch_matched_by_start_quality.csv", index=False)
    R.to_csv(T / "random_arm_null.csv", index=False)
    Q.to_csv(T / "batch_resolution_by_library.csv", index=False)
    C.to_csv(T / "censoring_by_library_arm.csv", index=False)

    out = {**m1, **m2, **m3, **m4, **m5, **m6}
    (T / "assay_accounting_summary.json").write_text(json.dumps(out, indent=2, sort_keys=True))
    print(f"\nwrote 5 tables + assay_accounting_summary.json ({len(out)} values)")


if __name__ == "__main__":
    main()
