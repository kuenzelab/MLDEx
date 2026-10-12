#!/usr/bin/env python3
# MLDEx - Figures for the rewritten manuscript (revision 3)
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Figures for the rewritten manuscript (revision 3).

Four figures are new or rebuilt because the gates changed what the paper claims:

  Fig 2  library-stratified partial eta^2.  Replaces the pooled forest plot.  Gate 4
         found that no library reproduces the pooled ordering, so a pooled-only figure
         would illustrate a quantity the paper no longer asserts.
  Fig 3  paired differences of empirical-Bayes factor spans, by library.  Marginal
         intervals were the wrong display: the inference is on the difference, and two
         overlapping marginal intervals can hide an ordering that the paired bootstrap
         resolves.
  Fig 4  batch size at a MATCHED ASSAY BUDGET with the minimum-detectable-effect band
         drawn on the axis.  The cycle-matched version reproduced the confound.
  Fig 5  acquisition x library with the nine-regressor greedy-vs-EI stratification as a
         second panel, so the reader can see the reversal is not an artefact of the
         variance surrogate.

No new simulation. Every input is a table already in results/tables/ or the run log.

Notes:
    - Figure 4 — batch size at a matched assay budget
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

S.apply_style()
T = S.TABLES
RNG = np.random.default_rng(20260728)

FACTOR_LABEL = {
    "acquisition": "Acquisition policy",
    "n_gain": "Assay batch size",
    "model": "Regressor",
    "embedding": "Representation",
    "n_start": "Initial set size",
    "dataset": "Library",
}
FACTOR_ORDER = ["acquisition", "n_gain", "model", "embedding", "n_start"]
STRATA = ["pooled"] + S.DATASET_ORDER


def fig2_stratified() -> None:
    """fig2_stratified.
    
    Notes:
        - --- left: grouped bars, factor on y, one bar per stratum ---------------------
        - A rank drawn as a plain point asserts a certainty the data do not carry: five
          factors
        - admit 120 orderings and three seeds do not determine which holds. Marker area
          and
        - opacity encode the scenario-bootstrap probability that the plotted rank
          survives
        - resampling, so a position held in 55% of draws is visibly not one held in
          100%.
    """
    st = pd.read_csv(T / "gate4_stratified_eta_sq.csv")
    piv = st.pivot(index="factor", columns="stratum", values="partial_eta_sq")
    piv = piv.reindex(FACTOR_ORDER)[STRATA]

    fig = plt.figure(figsize=(S.W2, 78 * S.MM))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.06)
    axL = fig.add_subplot(gs[0, 0])
    axR = fig.add_subplot(gs[0, 1])

    y = np.arange(len(FACTOR_ORDER))[::-1]
    h = 0.155
    cols = {"pooled": "#444444", **S.DATASET_COLOR}
    for i, s in enumerate(STRATA):
        off = (i - (len(STRATA) - 1) / 2) * h
        axL.barh(y + off, piv[s].to_numpy(), height=h * 0.92,
                 color=cols[s], edgecolor="white", linewidth=0.4,
                 label="Pooled" if s == "pooled" else s, zorder=3)
    axL.set_yticks(y)
    axL.set_yticklabels([FACTOR_LABEL[f] for f in FACTOR_ORDER])
    axL.set_xlabel("Partial $\\eta^2$ (share of variance in success rate)")
    axL.set_xlim(0, max(0.52, float(piv.to_numpy().max()) * 1.08))
    S.light_grid(axL, "x")
    axL.legend(loc="lower right", ncol=2, fontsize=S.FS_LEGEND,
               title="Analysis population", title_fontsize=S.FS_LEGEND)

    ranks = piv.rank(ascending=False, axis=0)
    x = np.arange(len(STRATA))
    rp = pd.read_csv(T / "rank_probabilities.csv")
    RPLAB = {"acquisition": "acquisition policy", "n_gain": "batch size",
             "model": "regressor", "embedding": "representation",
             "n_start": "initial set size"}
    pr = rp.pivot(index="factor", columns="stratum", values="p_modal")
    for f in FACTOR_ORDER:
        r = ranks.loc[f].to_numpy()
        col = S.EFFECT_FAMILY_COLOR.get(
            {"acquisition": "acquisition policy", "n_gain": "batch size (nGain)",
             "model": "regressor", "embedding": "representation",
             "n_start": "initial set (nStart)"}[f], S.GREY)
        axR.plot(x, r, linewidth=1.4, color=col, alpha=0.55, zorder=3)
        pvals = np.array([float(pr.loc[RPLAB[f], s]) if RPLAB[f] in pr.index else np.nan
                          for s in STRATA])
        pvals = np.where(np.isfinite(pvals), pvals, 1.0)
        axR.scatter(x, r, s=14 + 46 * pvals, color=col, alpha=0.35 + 0.65 * pvals,
                    edgecolor="white", linewidth=0.5, zorder=4)
        axR.annotate(FACTOR_LABEL[f], (x[-1] + 0.09, r[-1]), va="center", ha="left",
                     fontsize=S.FS_SMALL, color="#333333")
    for pv, lab in ((1.0, "1.0"), (0.6, "0.6")):
        axR.scatter([], [], s=14 + 46 * pv, color=S.GREY, alpha=0.35 + 0.65 * pv,
                    edgecolor="white", linewidth=0.5, label=lab)
    axR.legend(loc="lower left", fontsize=S.FS_SMALL, frameon=False,
               title="P(rank survives\nresampling)", title_fontsize=S.FS_SMALL,
               handletextpad=0.4, labelspacing=0.35, borderpad=0.2)
    axR.set_xticks(x)
    axR.set_xticklabels(["Pooled"] + S.DATASET_ORDER)
    axR.set_yticks(range(1, len(FACTOR_ORDER) + 1))
    axR.set_ylim(len(FACTOR_ORDER) + 0.45, 0.55)
    axR.set_ylabel("Rank within stratum (1 = largest)")
    axR.set_xlim(-0.35, len(STRATA) - 1 + 1.55)
    axR.axvspan(-0.35, 0.5, color="#f2f2f2", zorder=0)
    S.light_grid(axR, "y")

    S.panel_labels_outer(fig, [axL, axR], ["a", "b"])
    S.savefig(fig, "Fig2_stratified")
    print("  Fig2_stratified")


def fig3_spans() -> None:
    """fig3_spans.
    
    Notes:
        - Batch size is the only factor that changes the measurement budget, so its span
          is a
        - different quantity under a cycle-terminated and an assay-matched scoring.
          Drawing it
        - as a point would assert an identification the data do not support; it is drawn
          as the
        - interval between the two scorings that hold a resource fixed. The two
          modelling spans
        - Panel b previously carried three simultaneous encodings -- colour for the
          contrast,
        - marker shape for the scoring, fill for whether the interval excludes zero.
          Splitting
        - the two scorings into their own panels removes the shape channel, leaving
          colour and
        - fill, and puts the scoring dependence side by side where it can be read
          directly.
        - room at the right for the in-axes legend; the pooled row is the widest and
        - its batch interval must not reach under it
        - Any difference involving batch size is scoring-dependent, so both scorings are
          drawn
        - and the dependence is the result rather than a caveat on it. Circles are the
        - cycle-terminated scoring, squares the assay-matched one; the third contrast
          involves
        - no batch factor and has a single point because it is identified.
        - the assay-matched scoring, in its own panel. The contrast that involves no
          batch
        - factor is identified under either scoring, so it is drawn in both and is the
        - one x-range for both difference panels, so a shift between them is a real
          shift
    """
    sp = pd.read_csv(T / "gate23_spans_by_library.csv")
    df = pd.read_csv(T / "gate23_span_differences.csv")
    _alt = pd.read_csv(T / "spans_by_outcome.csv")
    _alt = _alt[_alt["outcome"] == "success_matched"].set_index(["stratum", "quantity"])

    qlab = {"batch 10->100": "Assay batch size (10 to 100)",
            "regressor": "Regressor", "representation": "Representation"}
    qorder = ["batch 10->100", "regressor", "representation"]
    qcol = {"batch 10->100": S.OKABE_ITO["orange"],
            "regressor": S.OKABE_ITO["green"],
            "representation": S.OKABE_ITO["blue"]}

    fig = plt.figure(figsize=(176 * S.MM, 82 * S.MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.85, 0.85], wspace=0.09)
    axL = fig.add_subplot(gs[0, 0])
    axR = fig.add_subplot(gs[0, 1])
    axR2 = fig.add_subplot(gs[0, 2], sharey=axR)

    y = np.arange(len(STRATA))[::-1]
    h = 0.24
    for i, q in enumerate(qorder):
        off = (i - 1) * h
        sub = sp[sp["quantity"] == q].set_index("stratum").reindex(STRATA)
        if q == "batch 10->100":
            alt = np.array([_alt.loc[(st, q), "eb_span"] for st in STRATA])
            base = sub["eb_span"].to_numpy()
            axL.hlines(y + off, np.minimum(alt, base), np.maximum(alt, base),
                       color=qcol[q], linewidth=3.0, alpha=0.45, zorder=2)
            for xv, mk in ((alt, "s"), (base, "o")):
                axL.plot(xv, y + off, mk, markersize=4.0, color=qcol[q],
                         markerfacecolor="white" if mk == "s" else qcol[q],
                         markeredgewidth=1.2, linestyle="none", zorder=4)
            axL.plot([], [], "o", color=qcol[q], label=qlab[q])
        else:
            axL.errorbar(sub["eb_span"], y + off,
                         xerr=[sub["eb_span"] - sub["ci_lo"],
                               sub["ci_hi"] - sub["eb_span"]],
                         fmt="o", markersize=4.5, linewidth=1.3, color=qcol[q],
                         label=qlab[q], zorder=3)
    axL.set_yticks(y)
    axL.set_yticklabels(["Pooled"] + S.DATASET_ORDER)
    axL.set_ylabel("Analysis population")
    axL.set_xlabel("Shrunken factor span (log-odds of success)")
    axL.set_xlim(0, None)
    S.light_grid(axL, "x")
    axL.axhspan(y[0] - 0.5, y[0] + 0.5, color="#f2f2f2", zorder=0)
    axL.set_xlim(0, max(float(sp["ci_hi"].max()),
                        float(_alt["eb_span"].max())) * 1.55)
    axL.legend(loc="upper right", fontsize=S.FS_SMALL, frameon=False,
               handletextpad=0.35, labelspacing=0.30, borderpad=0.2,
               borderaxespad=0.35)

    clab = {"representation - batch": "Representation $-$ batch size",
            "regressor - batch": "Regressor $-$ batch size",
            "regressor - representation": "Regressor $-$ representation"}
    corder = ["representation - batch", "regressor - batch",
              "regressor - representation"]
    ccol = {"representation - batch": S.OKABE_ITO["blue"],
            "regressor - batch": S.OKABE_ITO["green"],
            "regressor - representation": S.OKABE_ITO["purple"]}
    _adf = pd.read_csv(T / "span_differences_by_outcome.csv")
    _adf = _adf[_adf["outcome"] == "success_matched"].set_index(["stratum", "contrast"])
    for i, c in enumerate(corder):
        off = (i - 1) * h
        sub = df[df["contrast"] == c].set_index("stratum").reindex(STRATA)
        filled = sub["excludes_zero"].to_numpy()
        axR.errorbar(sub["diff"], y + off,
                     xerr=[sub["diff"] - sub["ci_lo"], sub["ci_hi"] - sub["diff"]],
                     fmt="none", linewidth=1.3, color=ccol[c], zorder=3)
        axR.scatter(sub["diff"], y + off, s=26, zorder=4, color=ccol[c],
                    edgecolors=ccol[c],
                    facecolors=np.where(filled, ccol[c], "white"),
                    linewidths=1.1, label=clab[c])
        if "batch" in c:
            a = np.array([_adf.loc[(st, c), "diff"] for st in STRATA])
            az = np.array([bool(_adf.loc[(st, c), "excludes_zero"]) for st in STRATA])
            alo = np.array([_adf.loc[(st, c), "ci_lo"] for st in STRATA])
            ahi = np.array([_adf.loc[(st, c), "ci_hi"] for st in STRATA])
        else:
            a, az = sub["diff"].to_numpy(), filled
            alo, ahi = sub["ci_lo"].to_numpy(), sub["ci_hi"].to_numpy()
        axR2.errorbar(a, y + off, xerr=[a - alo, ahi - a], fmt="none",
                      linewidth=1.3, color=ccol[c], zorder=3)
        axR2.scatter(a, y + off, s=26, zorder=4, color=ccol[c], edgecolors=ccol[c],
                     facecolors=np.where(az, ccol[c], "white"), linewidths=1.1)
    axR.axvline(0, color="#333333", linewidth=0.9, zorder=2)
    axR.set_yticks(y)
    axR.set_yticklabels(["Pooled"] + S.DATASET_ORDER)
    axR.set_ylabel("Analysis population")
    axR.set_xlabel("")
    axR.axhspan(y[0] - 0.5, y[0] + 0.5, color="#f2f2f2", zorder=0)
    axR.set_title("Cycle-terminated", fontsize=S.FS_SMALL, pad=3)
    S.light_grid(axR, "x")

    axR2.axvline(0, color="#333333", linewidth=0.9, zorder=2)
    axR2.axhspan(y[0] - 0.5, y[0] + 0.5, color="#f2f2f2", zorder=0)
    axR2.set_title("Assay-matched", fontsize=S.FS_SMALL, pad=3)
    axR2.set_xlabel("Paired difference of spans (log-odds)\n"
                    "(negative = batch size spans more)")
    axR2.tick_params(labelleft=False)
    S.light_grid(axR2, "x")

    _allo = min(float(df["ci_lo"].min()), float(_adf["ci_lo"].min()))
    _alhi = max(float(df["ci_hi"].max()), float(_adf["ci_hi"].max()))
    pad = 0.08 * (_alhi - _allo)
    for _a in (axR, axR2):
        _a.set_xlim(_allo - pad, _alhi + pad)
        _a.set_ylim(y[-1] - 0.55, y[0] + 0.55)
    axR.legend(loc="lower left", fontsize=S.FS_SMALL, frameon=False,
               handletextpad=0.35, labelspacing=0.30, borderpad=0.2,
               borderaxespad=0.35)
    axL.set_ylim(y[-1] - 0.55, y[0] + 0.55)

    S.panel_labels_outer(fig, [axL, axR, axR2], ["a", "b", "c"])
    S.savefig(fig, "Fig3_span_differences")
    print("  Fig3_span_differences")


def fig4_batch(runs: pd.DataFrame) -> dict:
    """fig4_batch.
    
    Notes:
        - This panel's contrasts are computed with the libraries pooled, so they are
          their own
        - comparison family: paired over the 12 (n_start x seed) cells and screened 24
          at a
        - time. Neither the per-library batch bounds nor the top-fifteen figure of 9.14
          pp
        - applies to it -- that one belongs to a family paired over 192 clusters.
        - --- left: success at matched assays, one line per n_start
          ----------------------
        - MDE band anchored on the n_gain = 20 level, averaged over n_start
        - both legends go to the upper left, which is the only corner either panel
          leaves
        - empty: success rises left to right in a, and every contrast in b that reaches
          the
        - --- right: every pairwise contrast against the MDE
          -----------------------------
    """
    cc = pd.read_csv(T / "gate1_common_ceiling.csv")
    _fam = pd.read_csv(T / "resolution_by_family.csv").set_index("family")
    mde = float(_fam.loc["batch contrasts, pooled", "mde_adjusted_pp"])
    piv = cc.pivot(index="n_start", columns="n_gain", values="success_at_ceiling") * 100

    fig = plt.figure(figsize=(S.W2, 76 * S.MM))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.1)
    axL = fig.add_subplot(gs[0, 0])
    axR = fig.add_subplot(gs[0, 1])

    cmap = plt.get_cmap(S.SEQ_CMAP)
    shades = [cmap(t) for t in np.linspace(0.18, 0.86, len(piv.index))]
    for c, ns in zip(shades, piv.index):
        axL.plot(S.N_GAIN, piv.loc[ns].to_numpy(), marker="o", markersize=4.5,
                 color=c, linewidth=1.5, zorder=3,
                 label=f"$n_{{\\mathrm{{start}}}}$ = {ns:,}")
    ref = float(piv[20].mean())
    axL.axhspan(ref - mde / 2, ref + mde / 2, color=S.OKABE_ITO["yellow"],
                alpha=0.35, zorder=1)
    axL.set_xscale("log")
    axL.set_xticks(S.N_GAIN)
    axL.set_xticklabels([str(g) for g in S.N_GAIN])
    axL.set_xlabel("Variants assayed per cycle")
    axL.set_ylabel("Campaigns reaching the target (%)")
    S.light_grid(axL, "y")
    axL.legend(loc="upper left", fontsize=S.FS_LEGEND, framealpha=0.92)

    ct = pd.read_csv(T / "gate1_contrasts_vs_mde.csv")
    ct["pair"] = ct["from"].astype(str) + " vs " + ct["to"].astype(str)
    pairs = ["10 vs 20", "10 vs 50", "10 vs 100", "20 vs 50", "20 vs 100", "50 vs 100"]
    ypos = np.arange(len(pairs))[::-1]
    for j, ns in enumerate(piv.index):
        sub = ct[ct["n_start"] == ns].set_index("pair").reindex(pairs)
        off = (j - (len(piv.index) - 1) / 2) * 0.17
        axR.scatter(sub["abs_gap_pp"], ypos + off, s=26, color=shades[j],
                    zorder=3, label=f"{ns:,}")
    axR.axvspan(0, mde, color=S.OKABE_ITO["vermillion"], alpha=0.13, zorder=1)
    axR.axvline(mde, color=S.OKABE_ITO["vermillion"], linewidth=1.1,
                linestyle=(0, (4, 2)), zorder=2)
    axR.set_yticks(ypos)
    axR.set_yticklabels(pairs)
    axR.set_ylabel("Batch sizes compared")
    axR.set_xlabel("Absolute difference in success rate (pp)")
    axR.set_xlim(0, float(ct["abs_gap_pp"].max()) * 1.14)
    axR.set_ylim(ypos[-1] - 0.75, ypos[0] + 1.35)
    S.light_grid(axR, "x")
    axR.legend(loc="upper left", ncol=2, fontsize=S.FS_LEGEND, columnspacing=0.8,
               handletextpad=0.3, title="Initial set size",
               title_fontsize=S.FS_LEGEND, framealpha=0.92,
               bbox_to_anchor=(0.015, 0.985))

    S.panel_labels_outer(fig, [axL, axR], ["a", "b"])
    S.savefig(fig, "Fig4_batch_matched")
    print("  Fig4_batch_matched")

    below = int((ct["abs_gap_pp"] <= mde).sum())
    return {"fig4_contrasts_below_mde": below, "fig4_contrasts_total": int(len(ct))}


def fig5_acq(runs: pd.DataFrame) -> dict:
    """fig5_acq.
    
    Notes:
        - --- left: success by library x policy, cluster-bootstrap intervals
          -------------
        - Block cluster count. The bootstrap below already resamples the block's
          clusters
        - (48 per library); this is the label for that same number, so it must come from
          the
        - block table and not from the full-set QC table, which reports 216.
        - Post-filter target counts, read from the library table rather than hardcoded.
          These
        - were previously the PRE-filter numbers, which mislabels PHOT as carrying two
          targets
        - when the campaigns search a library containing one -- the difference the
          paper's third
        - The random arm's interval rests on ~216 independent outcomes rather than one
          per
        - run, so it is not the same object as the other two. Drawn with caps and a
        - lighter line so the difference survives a reader who skips the caption.
        - ticks stop at the data; the headroom above is legend space, not an axis claim
        - E.3: the interval's meaning is stated in the running text, not on the axes.
          What
        - distinguishes the null arm's interval is the cap and dotted style, which
          survive.
        - --- right: greedy -> EI change, per regressor, pooled and on PHOT
          --------------
    """
    fig = plt.figure(figsize=(S.W2, 80 * S.MM))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.09)
    axL = fig.add_subplot(gs[0, 0])
    axR = fig.add_subplot(gs[0, 1])

    _sep = pd.read_csv(T / "si_separation_by_acquisition.csv").set_index("acquisition")
    eff = int(_sep.loc["random", "n_clusters"])
    cl = ["dataset", "n_start", "n_gain", "seed"]
    x = np.arange(len(S.DATASET_ORDER))
    w = 0.26
    _lp = pd.read_csv(T / "library_properties.csv").set_index("dataset")
    tgt = {ds: int(_lp.loc[ds, "n_target_variants_total"]
                   - _lp.loc[ds, "n_target_variants_removed_by_filter"])
           for ds in S.DATASET_ORDER}
    nbar = {ds: int((runs["dataset"] == ds).sum()) // len(S.ACQUISITIONS)
            for ds in S.DATASET_ORDER}
    top = 0.0
    for i, a in enumerate(S.ACQUISITIONS):
        m, lo, hi = [], [], []
        for ds in S.DATASET_ORDER:
            d = runs[(runs["dataset"] == ds) & (runs["acquisition"] == a)]
            g = d.groupby(cl, observed=True)["success"].mean().to_numpy()
            b = np.array([g[RNG.integers(0, len(g), len(g))].mean() for _ in range(2000)])
            m.append(100 * g.mean())
            lo.append(100 * np.percentile(b, 2.5))
            hi.append(100 * np.percentile(b, 97.5))
        m = np.array(m)
        top = max(top, float(np.max(hi)))
        axL.bar(x + (i - 1) * w, m, width=w * 0.92, color=S.ACQ_COLOR[a],
                edgecolor="white", linewidth=0.5, zorder=3,
                label=S.ACQ_LABEL[a].capitalize())
        is_null = a == "random"
        axL.errorbar(x + (i - 1) * w, m,
                     yerr=[m - np.array(lo), np.array(hi) - m],
                     fmt="none", ecolor="#333333", linewidth=0.9,
                     capsize=3.0 if is_null else 0,
                     capthick=0.9, linestyle=":" if is_null else "-", zorder=4)
    axL.set_xticks(x)
    axL.set_xticklabels([f"{ds}\n{tgt[ds]} target{'s' if tgt[ds] != 1 else ''}"
                         f"\n$n$ = {nbar[ds]:,}" for ds in S.DATASET_ORDER])
    axL.set_ylabel("Campaigns reaching the target (%)")
    S.light_grid(axL, "y")
    axL.set_ylim(0, top * 1.30)
    axL.set_yticks(np.arange(0, np.floor(top / 20) * 20 + 1, 20))
    leg = axL.legend(loc="upper right", fontsize=S.FS_LEGEND, title="Acquisition policy",
                     title_fontsize=S.FS_LEGEND)

    def _paired_ci(d: pd.DataFrame) -> tuple:
        """Cluster-paired greedy->EI difference with a bootstrap interval.

        Eighteen differences drawn as bare bars assert a precision the design does not
        have. Pairing is within (library, n_start, n_gain, seed) -- the unit that holds
        everything but the policy fixed -- and the interval is a bootstrap over those cells.
        """
        k = ["dataset", "n_start", "n_gain", "seed"]
        g = d[d["acquisition"] == "greedy"].groupby(k, observed=True)["success"].mean()
        e = d[d["acquisition"] == "ei"].groupby(k, observed=True)["success"].mean()
        dd = 100 * (e - g).dropna().to_numpy()
        if len(dd) < 3:
            return float("nan"), float("nan"), float("nan")
        b = np.array([dd[RNG.integers(0, len(dd), len(dd))].mean() for _ in range(2000)])
        return float(dd.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

    rows = []
    for mdl in S.MODELS:
        d = runs[runs["model"] == mdl]
        gp = 100 * d[d["acquisition"] == "greedy"]["success"].mean()
        ep = 100 * d[d["acquisition"] == "ei"]["success"].mean()
        dp = d[d["dataset"] == "PHOT"]
        gh = 100 * dp[dp["acquisition"] == "greedy"]["success"].mean()
        eh = 100 * dp[dp["acquisition"] == "ei"]["success"].mean()
        mpool, plo, phi = _paired_ci(d)
        mphot, hlo, hhi = _paired_ci(dp)
        rows.append({"model": mdl, "greedy_pooled": gp, "ei_pooled": ep,
                     "greedy_phot": gh, "ei_phot": eh,
                     "delta_pooled": ep - gp, "delta_phot": eh - gh,
                     "pooled_lo": plo, "pooled_hi": phi,
                     "phot_lo": hlo, "phot_hi": hhi})
    R = pd.DataFrame(rows).sort_values("delta_phot")
    R.to_csv(T / "acquisition_by_regressor.csv", index=False)

    yy = np.arange(len(R))
    _tp = int(_lp.loc["PHOT", "n_target_variants_total"]
              - _lp.loc["PHOT", "n_target_variants_removed_by_filter"])
    axR.barh(yy - 0.19, R["delta_pooled"], height=0.34, color="#9c9c9c",
             edgecolor="white", linewidth=0.4, zorder=3, label="Pooled over libraries")
    axR.errorbar(R["delta_pooled"], yy - 0.19,
                 xerr=[R["delta_pooled"] - R["pooled_lo"], R["pooled_hi"] - R["delta_pooled"]],
                 fmt="none", ecolor="#333333", linewidth=0.8, zorder=5)
    axR.barh(yy + 0.19, R["delta_phot"], height=0.34,
             color=S.DATASET_COLOR["PHOT"], edgecolor="white", linewidth=0.4,
             zorder=3, label=f"PHOT only ({_tp} target{'s' if _tp != 1 else ''})")
    axR.errorbar(R["delta_phot"], yy + 0.19,
                 xerr=[R["delta_phot"] - R["phot_lo"], R["phot_hi"] - R["delta_phot"]],
                 fmt="none", ecolor="#333333", linewidth=0.8, zorder=5)
    axR.axvline(0, color="#333333", linewidth=0.9, zorder=4)
    axR.set_yticks(yy)
    axR.set_yticklabels([S.MODEL_LABEL[m] for m in R["model"]])
    axR.set_xlabel("Greedy $\\rightarrow$ expected improvement (pp)\n"
                   "negative = exploration hurts")
    S.light_grid(axR, "x")
    axR.legend(loc="lower right", fontsize=S.FS_LEGEND)
    xl = axR.get_xlim()
    axR.set_xlim(xl[0], xl[1] * 1.02)
    axR.set_ylim(-0.7, len(R) - 0.3)

    S.panel_labels_outer(fig, [axL, axR], ["a", "b"])
    S.savefig(fig, "Fig5_acquisition")
    print("  Fig5_acquisition")

    return {"ei_worse_pooled_n_regressors": int((R["delta_pooled"] < 0).sum()),
            "ei_better_phot_n_regressors": int((R["delta_phot"] > 0).sum()),
            "ei_n_regressors": int(len(R)),
            "ei_phot_gain_min_pp": float(R["delta_phot"].min()),
            "ei_phot_gain_max_pp": float(R["delta_phot"].max())}


def main() -> int:
    runs = S.load_runs()
    out = {}
    print("figures (revision 3):")
    fig2_stratified()
    fig3_spans()
    out.update(fig4_batch(runs))
    out.update(fig5_acq(runs))
    S.write_numbers(population="block", update=out)
    print(f"\n{len(out)} results written to numbers.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
