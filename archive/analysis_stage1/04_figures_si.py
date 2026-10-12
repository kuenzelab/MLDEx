#!/usr/bin/env python3
# MLDEx - Stage 4 - supplementary figures S1..Sn
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Stage 4 - supplementary figures S1..Sn.

Same house style as the main text; own numbering. Run with --preview for fast PNGs.
Each figure has a self-contained caption in supplementary/supplementary.tex, and every
underlying table is already a CSV in results/tables (mirrored to supplementary/tables).

Notes:
    - See analysis/03_figures_main.py for the same guard and the reason it is needed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


_BOXPLOT_LABELS = ("tick_labels" if "tick_labels" in __import__("inspect").signature(
    __import__("matplotlib").axes.Axes.boxplot).parameters else "labels")
_LEGEND_ALIGN = {"alignment": "left"} if "alignment" in __import__("inspect").signature(
    __import__("matplotlib").legend.Legend.__init__).parameters else {}

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

S.apply_style()
T = S.TABLES
PREVIEW = False


def out(fig, stem: str) -> None:
    if PREVIEW:
        p = S.preview(fig, stem)
        print(f"  preview -> {p.relative_to(S.ROOT)}")
    else:
        S.savefig(fig, stem, si=True)
        print(f"  wrote supplementary/figures/{stem}.pdf + .png")


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(T / name)


def s1_per_library_heatmaps() -> None:
    """S1: the Figure 3 landscape, one panel per library."""
    c = read("combo_success_greedy_by_dataset.csv")
    fig, axes = plt.subplots(1, 4, figsize=(S.W2, 6.4), sharey=True)
    base = read("combo_success_greedy.csv").pivot(
        index="embedding", columns="model", values="success_ratio")
    from scipy.cluster.hierarchy import dendrogram, linkage
    from scipy.spatial.distance import pdist
    Z = linkage(pdist(base.reindex(columns=S.MODELS).to_numpy()), method="average")
    order = dendrogram(Z, no_plot=True, labels=list(base.index))["ivl"]

    for ax, ds in zip(axes, S.DATASET_ORDER):
        M = (c[c["dataset"] == ds].pivot(index="embedding", columns="model",
                                         values="success_ratio")
             .reindex(index=order, columns=S.MODELS))
        im = ax.imshow(M.to_numpy(), aspect="auto", cmap="crest", vmin=0, vmax=1)
        ax.set_xticks(range(len(S.MODELS)))
        ax.set_xticklabels([S.MODEL_LABEL[m] for m in S.MODELS], rotation=90, fontsize=S.FS_SMALL)
        ax.set_title(f"{ds}\n{S.LIBRARY_SIZE[ds]:,} variants", fontsize=S.FS_TICK)
        ax.tick_params(length=0)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([S.EMB_LABEL[e] for e in order], fontsize=S.FS_SMALL)
    for t, e in zip(axes[0].get_yticklabels(), order):
        t.set_color(S.FAMILY_COLOR[S.EMB_FAMILY[e]])
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.015)
    cb.set_label("Success ratio (greedy)", fontsize=S.FS_TICK)
    cb.ax.tick_params(labelsize=S.FS_SMALL)
    S.panel_labels_outer(fig, axes, "abcd")
    out(fig, "FigS1_landscape_per_library")


def s2_nstart_ngain_grid() -> None:
    """S2: success across the nStart x nGain design, per library and acquisition.

    Restricted to nStart <= 1000, the block that was run on all four libraries, so every
    cell of the grid is a measured value. nStart = 3000 was never run on YAP1 or RASK
    (see FigS13 and DECISIONS.md D5) and is reported separately rather than left as gaps
    here; the empty cells are not filled with estimates.
    """
    r = S.load_runs()
    levels = S.N_START_PRIMARY
    fig, axes = plt.subplots(3, 4, figsize=(S.W2, 5.4), sharex=True, sharey=True)
    for i, acq in enumerate(["greedy", "ei", "random"]):
        for j, ds in enumerate(S.DATASET_ORDER):
            ax = axes[i, j]
            d = r[(r["acquisition"] == acq) & (r["dataset"] == ds)]
            M = d.pivot_table(index="n_start", columns="n_gain", values="success",
                              aggfunc="mean").reindex(index=levels, columns=S.N_GAIN)
            im = ax.imshow(M.to_numpy(), aspect="auto", cmap="crest", vmin=0, vmax=1)
            for a in range(M.shape[0]):
                for b in range(M.shape[1]):
                    v = M.to_numpy()[a, b]
                    ax.text(b, a, "–" if np.isnan(v) else f"{100 * v:.0f}",
                            ha="center", va="center", fontsize=S.FS_SMALL,
                            color="white" if (not np.isnan(v) and v > 0.55) else "#222222")
            ax.set_xticks(range(len(S.N_GAIN))); ax.set_xticklabels(S.N_GAIN, fontsize=S.FS_SMALL)
            ax.set_yticks(range(len(levels))); ax.set_yticklabels(levels, fontsize=S.FS_SMALL)
            ax.tick_params(length=0)
            if i == 0:
                ax.set_title(ds, fontsize=S.FS_TITLE)
            if j == 0:
                ax.set_ylabel(f"{S.ACQ_LABEL[acq]}\n$n_{{start}}$", fontsize=S.FS_TICK)
            if i == 2:
                ax.set_xlabel("$n_{gain}$", fontsize=S.FS_TICK)
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.015)
    cb.set_label("Success ratio (%)", fontsize=S.FS_TICK)
    cb.ax.tick_params(labelsize=S.FS_SMALL)
    out(fig, "FigS2_nstart_ngain_grid")


def s3_combination_forest() -> None:
    """S3: every combination with its scenario-cluster bootstrap interval.

    All 216 combinations in one column gave a 3 pt row pitch and the labels ran into one
    another. Split across two columns, ranks 1-108 and 109-216, the pitch roughly doubles
    and every label is legible.
    
    Notes:
        - The rank prefix on every label carries the ordering; the two columns share one
        - x-axis so a row's position across columns is never read as equivalent.
    """
    b = (read("boot_by_combination.csv")
         .sort_values("success_ratio", ascending=False).reset_index(drop=True))
    b["label"] = [f"{S.EMB_LABEL[e]} × {S.MODEL_LABEL[m]}"
                  for e, m in zip(b["embedding"], b["model"])]
    half = int(np.ceil(len(b) / 2))
    chunks = [b.iloc[:half], b.iloc[half:]]

    fig, axes = plt.subplots(1, 2, figsize=(S.W2, 8.9), sharex=True,
                             gridspec_kw={"wspace": 0.22})
    xlo = max(0.0, b["boot_lo"].min() - 0.02)
    xhi = min(1.0, b["boot_hi"].max() + 0.02)

    for ax, chunk in zip(axes, chunks):
        y = np.arange(len(chunk))
        col = [S.FAMILY_COLOR[S.EMB_FAMILY[e]] for e in chunk["embedding"]]
        ax.hlines(y, chunk["boot_lo"], chunk["boot_hi"], color=col, linewidth=1.0)
        ax.scatter(chunk["success_ratio"], y, s=7, c=col, linewidths=0, zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{r + 1}  {lab}" for r, lab
                            in zip(chunk.index, chunk["label"])], fontsize=5.6)
        for t, e in zip(ax.get_yticklabels(), chunk["embedding"]):
            t.set_color(S.FAMILY_COLOR[S.EMB_FAMILY[e]])
        ax.set_ylim(len(chunk) - 0.5, -0.5)
        ax.set_xlim(xlo, xhi)
        ax.tick_params(axis="y", length=0, labelsize=5.6)
        ax.tick_params(axis="x", labelsize=S.FS_SMALL)
        S.light_grid(ax, axis="x")

    fig.supxlabel("Success ratio under greedy acquisition "
                  "(95 % bootstrap confidence interval)", fontsize=S.FS_LABEL)
    fig.legend(handles=[mpatches.Patch(color=S.FAMILY_COLOR[f], label=f)
                        for f in S.FAMILY_ORDER],
               loc="lower center", bbox_to_anchor=(0.5, -0.028), ncol=4,
               fontsize=S.FS_SMALL, handlelength=0.9, columnspacing=1.4)
    out(fig, "FigS3_combination_forest")


def s3b_combination_forest_plain() -> None:
    """S3, version 2: one colour, plus the continuous rank curve across the top.

    The family-coloured variant (s3_combination_forest) spends seven hues on both the
    labels and the intervals, which competes with the ranking the plot exists to show;
    representation families are already legible in Fig 3. Here a single hue keeps the
    ordering dominant and the rank curve restores the global view that splitting into
    two columns costs.
    """
    b = (read("boot_by_combination.csv")
         .sort_values("success_ratio", ascending=False).reset_index(drop=True))
    b["label"] = [f"{S.EMB_LABEL[e]} × {S.MODEL_LABEL[m]}"
                  for e, m in zip(b["embedding"], b["model"])]
    half = int(np.ceil(len(b) / 2))
    chunks = [b.iloc[:half], b.iloc[half:]]
    COL = S.OKABE_ITO["blue"]

    fig = plt.figure(figsize=(S.W2, 9.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.11, 1.0], hspace=0.05, wspace=0.22)
    axr = fig.add_subplot(gs[0, :])
    axes = [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    xlo = max(0.0, b["boot_lo"].min() - 0.02)
    xhi = min(1.0, b["boot_hi"].max() + 0.02)

    rank = np.arange(1, len(b) + 1)
    axr.fill_between(rank, b["boot_lo"], b["boot_hi"], color=COL, alpha=0.20,
                     linewidth=0)
    axr.plot(rank, b["success_ratio"], color=COL, linewidth=1.4)
    axr.axvline(half + 0.5, color="#444444", linewidth=0.9, linestyle=(0, (3, 2)))
    axr.set_xlim(1, len(b)); axr.set_ylim(xlo, xhi)
    axr.set_xticks([1, half, len(b)])
    axr.set_xlabel("Rank", fontsize=S.FS_SMALL, labelpad=1)
    axr.set_ylabel("Success\nratio", fontsize=S.FS_SMALL, linespacing=1.2)
    axr.tick_params(labelsize=S.FS_SMALL)
    S.light_grid(axr)

    for ax, chunk in zip(axes, chunks):
        y = np.arange(len(chunk))
        ax.hlines(y, chunk["boot_lo"], chunk["boot_hi"], color=COL, linewidth=1.0,
                  alpha=0.85)
        ax.scatter(chunk["success_ratio"], y, s=7, color=COL, linewidths=0, zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{r + 1}  {lab}" for r, lab
                            in zip(chunk.index, chunk["label"])], fontsize=5.6)
        ax.set_ylim(len(chunk) - 0.5, -0.5)
        ax.set_xlim(xlo, xhi)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=S.FS_SMALL)
        S.light_grid(ax, axis="x")

    fig.supxlabel("Success ratio under greedy acquisition "
                  "(95 % bootstrap confidence interval)", fontsize=S.FS_LABEL)
    out(fig, "FigS3v2_combination_forest_single_colour")


def s4_mcnemar_matrix() -> None:
    """S4: Holm-corrected McNemar matrix over the top 15 combinations.
    
    Notes:
        - Panel b previously showed the Holm-adjusted p-values as a matrix. Every one of
          the
        - 105 values is 1.0, so the panel was a uniform block of colour carrying a
          single bit
        - the headline count ("0 of 105 significant") belongs in the caption, not a
          suptitle
    """
    m = read("mcnemar_top15_greedy.csv")
    combos = sorted(set(m["combo_a"]) | set(m["combo_b"]))
    rank = read("combo_success_greedy.csv")
    rank["combo"] = rank["embedding"] + " x " + rank["model"]
    rk = rank.set_index("combo")["success_ratio"]
    combos = sorted(combos, key=lambda c: -rk.get(c, 0))
    idx = {c: i for i, c in enumerate(combos)}
    n = len(combos)
    D = np.full((n, n), np.nan)
    P = np.full((n, n), np.nan)
    for _, r in m.iterrows():
        i, j = idx[r["combo_a"]], idx[r["combo_b"]]
        D[i, j] = r["diff_pp"]; D[j, i] = -r["diff_pp"]
        P[i, j] = P[j, i] = r["p_holm"]

    fig, axes = plt.subplots(1, 2, figsize=(S.W2, 3.55),
                             gridspec_kw={"width_ratios": [1.0, 0.82]})
    v = np.nanmax(np.abs(D))
    im = axes[0].imshow(D, cmap="vlag", vmin=-v, vmax=v)
    axes[0].set_title("Difference in success ratio (pp)", fontsize=S.FS_TICK)
    cb0 = fig.colorbar(im, ax=axes[0], fraction=0.045, pad=0.02)
    cb0.ax.tick_params(labelsize=S.FS_SMALL)

    lbl = []
    for c in combos:
        e, _, mo = c.partition(" x ")
        lbl.append(f"{S.EMB_LABEL.get(e, e)} × {S.MODEL_LABEL.get(mo, mo)}")
    ax = axes[0]
    n_ = len(combos)
    ax.set_xticks(range(n_)); ax.set_yticks(range(n_))
    ax.set_xticklabels(lbl, rotation=90, fontsize=5.8)
    ax.set_yticklabels(lbl, fontsize=5.8)
    ax.tick_params(length=0)

    axb = axes[1]
    h = m["cohens_h"].abs().to_numpy()
    axb.hist(h, bins=np.arange(0, max(h.max(), 0.2) + 0.02, 0.02),
             color=S.OKABE_ITO["blue"], edgecolor="white", linewidth=0.4)
    axb.axvline(0.2, color=S.OKABE_ITO["vermillion"], linewidth=1.1,
                linestyle=(0, (4, 2)))
    axb.text(0.2, axb.get_ylim()[1] * 0.97, "  small effect (h = 0.2)",
             fontsize=S.FS_SMALL, color=S.OKABE_ITO["vermillion"], va="top")
    axb.set_xlabel("|Cohen's $h$| between top-15 combinations")
    axb.set_ylabel("Pairs")
    axb.set_title("Effect sizes of the 105 pairwise differences", fontsize=S.FS_TICK)
    S.light_grid(axb)
    n_sig = int((m["p_holm"] < 0.05).sum())
    axb.text(0.97, 0.72,
             f"{n_sig} of {len(m)} pairs reach\nHolm-adjusted $p$ < 0.05\n\n"
             f"median |h| = {np.median(h):.3f}\nmaximum |h| = {h.max():.3f}",
             transform=axb.transAxes, ha="right", va="top", fontsize=S.FS_SMALL,
             linespacing=1.6,
             bbox=dict(facecolor="white", edgecolor="#cccccc", linewidth=0.6,
                       boxstyle="round,pad=0.4"))

    S.panel_labels_outer(fig, axes, "ab")
    out(fig, "FigS4_mcnemar_top15")


def s5_seed_and_lodo() -> None:
    """S5: replicate agreement and leave-one-dataset-out rank stability."""
    sc = read("robustness_combo_seed_agreement.csv")
    lo = read("robustness_lodo_full_table.csv")
    fig, axes = plt.subplots(1, 3, figsize=(S.W2, 3.0))

    ax = axes[0]
    cols = [c for c in sc.columns if c in {"42", "43", "44"}]
    if len(cols) >= 2:
        ax.scatter(sc[cols[0]], sc[cols[1]], s=8, linewidths=0,
                   color=S.OKABE_ITO["blue"], alpha=0.7)
        lim = [0, max(sc[cols[:2]].max().max() * 1.05, 0.1)]
        ax.plot(lim, lim, color=S.GREY, linewidth=0.6, linestyle=(0, (3, 2)))
        ax.set_xlabel(f"Success ratio, seed {cols[0]}")
        ax.set_ylabel(f"Success ratio, seed {cols[1]}")
        r = float(sc[cols[0]].corr(sc[cols[1]]))
        ax.text(0.04, 0.95, f"$r$ = {r:.3f}\n{len(sc)} combinations",
                transform=ax.transAxes, va="top", fontsize=S.FS_SMALL)
    S.light_grid(ax)

    ax = axes[1]
    ax.hist(sc["range_pp"], bins=30, color=S.OKABE_ITO["green"])
    ax.set_xlabel("Seed-to-seed range per combination (pp)")
    ax.set_ylabel("Combinations")
    ax.axvline(sc["range_pp"].median(), color="#333333", linewidth=0.7)
    ax.text(sc["range_pp"].median(), ax.get_ylim()[1] * 0.92,
            f" median {sc['range_pp'].median():.1f} pp", fontsize=S.FS_SMALL)
    S.light_grid(ax)

    ax = axes[2]
    ranks = [c for c in lo.columns if c.endswith("_rank") and c != "full_rank"]
    for i, c in enumerate(ranks):
        ax.scatter(lo["full_rank"], lo[c], s=5, linewidths=0,
                   color=S.OKABE_ITO_CYCLE[i], alpha=0.7,
                   label=c.replace("without_", "").replace("_rank", ""))
    ax.plot([1, len(lo)], [1, len(lo)], color=S.GREY, linewidth=0.6, linestyle=(0, (3, 2)))
    ax.set_xlabel("Rank, all four libraries")
    ax.set_ylabel("Rank, one library held out")
    ax.legend(fontsize=S.FS_SMALL, title="Held out", title_fontsize=S.FS_SMALL, loc="upper left")
    S.light_grid(ax)
    S.panel_labels_outer(fig, axes, "abc")
    out(fig, "FigS5_robustness")


def s6_failure_anatomy() -> None:
    """S6: how campaigns end, and how far the failures got.
    
    Notes:
        - each bar names its own policy, so no separate "bars are ..." note is needed
        - tucked just under the rotated policy labels rather than a third of a panel
          below
        - One point per library x failure mode, so a library legitimately appears up to
          three
        - times. Writing its name beside every point made that look like duplicated
          labels
        - and the repeats collided; the library is carried by marker shape instead.
        - Only the shape key is needed: the outcome colours are already defined by the
          shared
        - legend above panel a, so repeating them here would be the same key twice.
        - Blue, not grey: grey is the "hit 40-cycle cap" outcome colour in this very
          panel,
        - so a grey key marker would read as an outcome rather than a shape sample.
    """
    st = read("failure_status_by_dataset_acquisition.csv")
    dp = read("failure_depth_by_dataset_status.csv")
    fig, axes = plt.subplots(1, 2, figsize=(S.W2, 3.0))

    ax = axes[0]
    order = ["success", "plateau", "timeout", "max_cycles"]
    colr = {"success": S.OKABE_ITO["green"], "plateau": S.OKABE_ITO["orange"],
            "timeout": S.OKABE_ITO["vermillion"], "max_cycles": S.GREY}
    STATUS = {"success": "Reached target", "plateau": "Plateaued",
              "timeout": "Ran out of time", "max_cycles": "Hit 40-cycle cap"}
    ACQ_SHORT = {"greedy": "greedy", "ei": "EI", "random": "random"}

    k = 0
    bar_x, bar_lab, group_centre = [], [], []
    for ds in S.DATASET_ORDER:
        first = k
        for acq in ["greedy", "ei", "random"]:
            d = st[(st["dataset"] == ds) & (st["acquisition"] == acq)]
            b = 0.0
            for s in order:
                v = float(d.loc[d["final_status"] == s, "frac_of_cell"].sum())
                ax.bar(k, v, bottom=b, color=colr[s], width=0.78,
                       label=STATUS[s] if k == 0 else None)
                b += v
            bar_x.append(k); bar_lab.append(ACQ_SHORT[acq])
            k += 1
        group_centre.append(((first + k - 1) / 2, ds))
        k += 0.7
    ax.set_xticks(bar_x)
    ax.set_xticklabels(bar_lab, rotation=45, ha="right", fontsize=S.FS_SMALL)
    ax.tick_params(axis="x", pad=1)
    ax.set_ylabel("Fraction of runs"); ax.set_ylim(0, 1)
    for xc, ds in group_centre:
        ax.text(xc, -0.205, ds, transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=S.FS_TICK, fontweight="bold")
    ax.legend(fontsize=S.FS_SMALL, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, 1.20), columnspacing=1.0, handlelength=1.0)

    ax = axes[1]
    MARK = {"GFP": "o", "YAP1": "s", "RASK": "^", "PHOT": "D"}
    for s in ["plateau", "timeout", "max_cycles"]:
        d = dp[dp["final_status"] == s]
        for _, r in d.iterrows():
            ax.scatter(r["median_cycles"], r["median_rel_shortfall"],
                       marker=MARK.get(r["dataset"], "o"), s=34, color=colr[s],
                       linewidths=0.5, edgecolor="white", zorder=3)
    ax.set_xlabel("Median cycles completed")
    ax.set_ylabel("Median shortfall to target\n(fraction of target)")
    S.light_grid(ax)

    ax.set_xlim(3, 46)
    ax.legend(handles=[
        Line2D([], [], marker=MARK[ds], linestyle="",
               markerfacecolor=S.OKABE_ITO["blue"],
               markeredgecolor="white", markersize=5, label=ds)
        for ds in S.DATASET_ORDER],
        loc="upper left", bbox_to_anchor=(0.40, 1.02), ncol=2, fontsize=S.FS_SMALL,
        title="Library", title_fontsize=S.FS_SMALL, **_LEGEND_ALIGN,
        columnspacing=1.2)
    S.light_grid(ax)
    S.panel_labels_outer(fig, axes, "ab")
    out(fig, "FigS6_failure_anatomy")


def s7_ddg() -> None:
    """S7: DDG against fitness, and what the DDG filter removes.

    Panel a is drawn on variants that carry a computed DDG, not on the whole library.
    Where a value was never computed the column holds 0.0, and on PHOT that is 99.8% of
    the rows: plotting them puts the entire library on a single vertical line at zero and
    collapses the axis, which is what the earlier version of this figure did. The x-limits
    came from quantile(0.001) and quantile(0.999), both of which are 0.0 once the column
    is mostly zeros, so PHOT was rendered on a degenerate range rather than on its true
    -1.59 to 4.93. The coverage itself is the subject of Table S18; here it only has to
    stop distorting the axis.

    Panel b keeps the whole library, because what the filter did is a fact about the
    library and not about the scored subset.
    
    Notes:
        - alpha and marker size track the point count: 306 points (PHOT) and 12,044
          (GFP)
        - cannot share a setting, and the value tuned for GFP renders PHOT invisible
        - full range of the computed values, padded; never a quantile of a column that
          is
        - Panel b splits "kept" into the variants the filter actually evaluated and the
        - variants it never had a value for. A removed variant necessarily carries a
        - computed value, so there is no fourth box. Collapsing the first two, as the
        - earlier version did, makes a filter that never ran on 99.8% of PHOT look like
          a
    """
    fig, axes = plt.subplots(2, 4, figsize=(S.W2, 4.8))
    cov = read("ddg_coverage_by_library.csv").set_index("dataset")
    for j, ds in enumerate(S.DATASET_ORDER):
        p = S.ROOT / "Data" / "Protein_Gym_Datasets" / f"{ds}.csv"
        d = pd.read_csv(p, low_memory=False)
        gcol = [c for c in d.columns if "G" in c and ("Δ" in c or "dd" in c.lower())][0]
        g = pd.to_numeric(d[gcol], errors="coerce")
        y = pd.to_numeric(d["Norm_Score_1"], errors="coerce")
        ok = g.notna() & y.notna()
        scored = ok & (g != 0)

        ax = axes[0, j]
        n_pts = int(scored.sum())
        a = float(np.clip(30.0 / max(n_pts, 1) ** 0.5, 0.08, 0.85))
        sz = 0.6 if n_pts > 5000 else 3.0
        ax.scatter(g[scored], y[scored], s=sz, alpha=a, linewidths=0,
                   color=S.DATASET_COLOR[ds], rasterized=True)
        ax.axvline(0.5, color="#333333", linewidth=0.6, linestyle=(0, (3, 2)))
        ax.set_title(f"{ds}   $\\rho$ = {cov.loc[ds, 'rho_scored_only']:+.3f}",
                     fontsize=S.FS_TICK)
        ax.set_xlabel("$\\Delta\\Delta G$")
        if j == 0:
            ax.set_ylabel("Normalised score")
        lo, hi = float(g[scored].min()), float(g[scored].max())
        pad = 0.04 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
        S.light_grid(ax)

        ax = axes[1, j]
        keep = g <= 0.5
        ax.boxplot([y[ok & keep & scored].dropna(),
                    y[ok & keep & ~scored].dropna(),
                    y[ok & ~keep].dropna()],
                   **{_BOXPLOT_LABELS: ["kept,\ncomputed", "kept,\nno value", "removed"]},
                   widths=0.55,
                   flierprops=dict(marker=".", markersize=0.6, alpha=0.2),
                   medianprops=dict(color=S.OKABE_ITO["vermillion"], linewidth=1.0))
        ax.tick_params(axis="x", labelsize=S.FS_SMALL)
        if j == 0:
            ax.set_ylabel("Normalised score")
        S.light_grid(ax)
    S.panel_labels_outer(fig, [axes[0, 0], axes[1, 0]], "ab")
    out(fig, "FigS7_ddg")


def s8_ranking_trajectories() -> None:
    """S8: surrogate ranking quality and regret over cycles.
    
    Notes:
        - A fourth, empty column holds the key. Inside panel c it covered the curves,
          and
        - twelve lines per panel leave no reliably empty corner to move it to.
    """
    tr = read("trajectories_by_dataset_acquisition.csv")
    fig, allax = plt.subplots(1, 4, figsize=(S.W2, 3.0),
                              gridspec_kw={"width_ratios": [1, 1, 1, 0.42]})
    axes, axleg = allax[:3], allax[3]
    axleg.axis("off")
    for ax, (col, lab) in zip(axes, [("regret_median", "Normalised regret"),
                                     ("ndcg10_median", "NDCG@10"),
                                     ("spearman_median", "Pool Spearman")]):
        for ds in S.DATASET_ORDER:
            for acq, ls in (("greedy", "-"), ("ei", (0, (4, 2))), ("random", (0, (1, 1.6)))):
                d = tr[(tr["dataset"] == ds) & (tr["acquisition"] == acq)]
                d = d[d["n"] >= 30].sort_values("cycle")
                ax.plot(d["cycle"], d[col], color=S.DATASET_COLOR[ds],
                        linestyle=ls, linewidth=0.85)
        ax.set_xlabel("Cycle"); ax.set_ylabel(lab)
        ax.set_xlim(1, 34)
        S.light_grid(ax)
    axes[0].set_yscale("log")
    lib_h = [Line2D([], [], color=S.DATASET_COLOR[d], linewidth=1.4, label=d)
             for d in S.DATASET_ORDER]
    acq_h = [Line2D([], [], color="#333333", linestyle=ls, linewidth=1.2,
                    label=S.ACQ_LABEL[a])
             for a, ls in (("greedy", "-"), ("ei", (0, (4, 2))),
                           ("random", (0, (1, 1.6))))]
    leg1 = axleg.legend(handles=lib_h, loc="upper left", bbox_to_anchor=(-0.10, 1.0),
                        fontsize=S.FS_SMALL, title="Library",
                        title_fontsize=S.FS_SMALL, **_LEGEND_ALIGN,
                        handlelength=1.6)
    axleg.add_artist(leg1)
    axleg.legend(handles=acq_h, loc="upper left", bbox_to_anchor=(-0.10, 0.52),
                 fontsize=S.FS_SMALL, title="Acquisition",
                 title_fontsize=S.FS_SMALL, handlelength=1.6, **_LEGEND_ALIGN)
    S.panel_labels_outer(fig, axes, "abc")
    out(fig, "FigS8_ranking_trajectories")


def s9_calibration() -> None:
    """S9: does cycle-1 ranking quality predict eventual success?"""
    c = read("cycle1_metric_predicts_success.csv")
    fig, ax = plt.subplots(figsize=(S.W1 * 1.7, 2.9))
    metrics = list(dict.fromkeys(c["metric"]))
    w = 0.8 / len(S.DATASET_ORDER + ["all"])
    for i, ds in enumerate(S.DATASET_ORDER + ["all"]):
        d = c[c["dataset"] == ds].set_index("metric").reindex(metrics)
        x = np.arange(len(metrics)) + i * w - 0.4 + w / 2
        ax.bar(x, d["spearman_vs_success"].to_numpy(), width=w * 0.92,
               color=S.DATASET_COLOR.get(ds, "#444444"), label=ds)
    ax.axhline(0, color="#333333", linewidth=0.6)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([m.replace("_", " ") for m in metrics], fontsize=S.FS_TICK)
    ax.set_ylabel("Spearman of cycle-1 metric\nwith eventual success")
    ax.legend(fontsize=S.FS_SMALL, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    S.light_grid(ax)
    out(fig, "FigS9_cycle1_calibration")


def s10_cost() -> None:
    """S10: compute cost per representation and regressor."""
    e = read("cost_by_embedding.csv").sort_values("cpu_hours_per_run")
    m = read("cost_by_model.csv").sort_values("cpu_hours_per_run")
    fig, axes = plt.subplots(1, 3, figsize=(S.W2, 3.4))
    ax = axes[0]
    ax.barh(range(len(e)), e["cpu_hours_per_run"] * 60,
            color=[S.FAMILY_COLOR[S.EMB_FAMILY[x]] for x in e["embedding"]])
    ax.set_yticks(range(len(e)))
    ax.set_yticklabels([S.EMB_LABEL[x] for x in e["embedding"]], fontsize=S.FS_SMALL)
    ax.set_xlabel("CPU-minutes per run (mean)")
    S.light_grid(ax, axis="x")

    ax = axes[1]
    ax.barh(range(len(m)), m["cpu_hours_per_run"] * 60,
            color=[S.MODEL_FAMILY_COLOR[S.MODEL_FAMILY[x]] for x in m["model"]])
    ax.set_yticks(range(len(m)))
    ax.set_yticklabels([S.MODEL_LABEL[x] for x in m["model"]], fontsize=S.FS_SMALL)
    ax.set_xlabel("CPU-minutes per run (mean)")
    S.light_grid(ax, axis="x")

    ax = axes[2]
    ax.barh(range(len(e)), e.sort_values("cpu_hours_per_run")["successes_per_cpu_hour"],
            color=[S.FAMILY_COLOR[S.EMB_FAMILY[x]] for x in e["embedding"]])
    ax.set_yticks(range(len(e)))
    ax.set_yticklabels([S.EMB_LABEL[x] for x in e["embedding"]], fontsize=S.FS_SMALL)
    ax.set_xlabel("Successes per CPU-hour")
    ax.set_xscale("log")
    S.light_grid(ax, axis="x")
    S.panel_labels_outer(fig, axes, "abc")
    out(fig, "FigS10_cost")


def s11_variance() -> None:
    """S11: ANOVA partial eta^2 beside random-forest permutation importance.
    
    Notes:
        - F.4: the run log's column names are not the nouns the manuscript uses, and an
        - axis label with no caption beside it has nothing to explain it.
    """
    a = read("variance_decomposition_anova.csv")
    r = read("variance_decomposition_rf_permutation.csv")
    a = a[a["term"] != "Residual"].sort_values("partial_eta_sq", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(S.W2, 2.9))
    ax = axes[0]
    ax.barh(range(len(a)), a["partial_eta_sq"], color=S.OKABE_ITO["blue"])
    ax.set_yticks(range(len(a)))
    ax.set_yticklabels([S.display(x).capitalize() for x in a["term"]],
                       fontsize=S.FS_TICK)
    ax.set_xlabel("Partial $\\eta^2$")
    S.light_grid(ax, axis="x")
    ax = axes[1]
    r = r.sort_values("importance_share")
    ax.barh(range(len(r)), r["importance_share"], color=S.OKABE_ITO["green"])
    ax.set_yticks(range(len(r)))
    ax.set_yticklabels([S.display(x).capitalize() for x in r["factor"]],
                       fontsize=S.FS_TICK)
    ax.set_xlabel("Share of permutation importance")
    S.light_grid(ax, axis="x")
    S.panel_labels_outer(fig, axes, "ab")
    out(fig, "FigS11_variance_decomposition")


def s12_model_comparison() -> None:
    """S12: reported GEE against the variational GLMM, coefficient by coefficient."""
    p = T / "headline_model_glmm_vs_gee.csv"
    if not p.exists():
        print("  (skipped S12: no GLMM/GEE comparison table)")
        return
    c = pd.read_csv(p)
    fig, axes = plt.subplots(1, 2, figsize=(S.W2 * 0.75, 3.0))
    ax = axes[0]
    ax.scatter(c["log_odds_gee"], c["log_odds_glmm"], s=10, linewidths=0,
               color=S.OKABE_ITO["blue"])
    lim = [min(c["log_odds_gee"].min(), c["log_odds_glmm"].min()) - 0.2,
           max(c["log_odds_gee"].max(), c["log_odds_glmm"].max()) + 0.2]
    ax.plot(lim, lim, color=S.GREY, linewidth=0.6, linestyle=(0, (3, 2)))
    ax.set_xlabel("GEE log-odds (reported)"); ax.set_ylabel("GLMM log-odds")
    ax.text(0.04, 0.95, f"$r$ = {c['log_odds_gee'].corr(c['log_odds_glmm']):.4f}",
            transform=ax.transAxes, va="top", fontsize=S.FS_TICK)
    S.light_grid(ax)
    ax = axes[1]
    ax.hist(c["se_ratio_glmm_over_gee"], bins=20, color=S.OKABE_ITO["orange"])
    ax.axvline(1.0, color="#333333", linewidth=0.7)
    ax.set_xlabel("SE ratio, GLMM / GEE")
    ax.set_ylabel("Coefficients")
    S.light_grid(ax)
    S.panel_labels_outer(fig, axes, "ab")
    out(fig, "FigS12_model_comparison")


def s13_missingness() -> None:
    """S13: which design cells were never run."""
    av = pd.read_csv(T / "qc_nstart_availability_by_library.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(S.W1 * 1.6, 2.4))
    M = av.reindex(S.DATASET_ORDER).to_numpy()
    im = ax.imshow(M, cmap="crest", vmin=0, vmax=100, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.0f}%", ha="center", va="center", fontsize=S.FS_TICK,
                    color="white" if M[i, j] > 55 else "#222222")
    ax.set_xticks(range(len(av.columns))); ax.set_xticklabels(av.columns)
    ax.set_yticks(range(len(S.DATASET_ORDER))); ax.set_yticklabels(S.DATASET_ORDER)
    ax.set_xlabel("$n_{start}$"); ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.045)
    cb.set_label("% of design cells present", fontsize=S.FS_TICK)
    cb.ax.tick_params(labelsize=S.FS_SMALL)
    out(fig, "FigS13_design_completeness")


def s14_pooling_per_model() -> None:
    """S14: the pooling contrast broken out, with paired-test annotation.
    
    Notes:
        - Scenario-cluster bootstrap, not Wilson: the runs behind each bar are nine
        - regressors within each of 48 scenarios and share a starting set, so a
        - binomial interval over the run count is too narrow (about two thirds the
        - width here). The paired tests marked with an asterisk below are unaffected
    """
    p = read("pooling_success_by_family_dataset.csv")
    pt = read("pooling_paired_tests.csv")
    fams = [f for f in S.EMBEDDINGS if f in set(p["family"])]
    lab = {"georgiev": "Georgiev", "prot_t5": "ProtT5", "esm2_t33_650M": "ESM-2 650M"}
    fig, axes = plt.subplots(1, 3, figsize=(S.W2, 3.0), sharey=True)
    w = 0.26
    for ax, f in zip(axes, fams):
        for i, pool in enumerate(["global", "site", "delta"]):
            d = p[(p["family"] == f) & (p["pooling"] == pool)].set_index("dataset")
            d = d.reindex(S.DATASET_ORDER)
            x = np.arange(4) + (i - 1) * w
            ax.bar(x, d["success_ratio"], width=w * 0.92,
                   color={"global": "#bbbbbb", "site": S.OKABE_ITO["orange"],
                          "delta": S.OKABE_ITO["purple"]}[pool], label=pool)
            ax.errorbar(x, d["success_ratio"],
                        yerr=[d["success_ratio"] - d["boot_lo"],
                              d["boot_hi"] - d["success_ratio"]],
                        fmt="none", ecolor="#333333", elinewidth=0.5)
        for _, r in pt[pt["family"] == f].iterrows():
            if r["p_holm"] < 0.05:
                j = S.DATASET_ORDER.index(r["dataset"])
                i = 1 if r["contrast"].startswith("site") else 2
                ax.text(j + (i - 1) * w, 0.02, "*", ha="center", fontsize=S.FS_TITLE,
                        color="#222222")
        ax.set_xticks(range(4)); ax.set_xticklabels(S.DATASET_ORDER, fontsize=S.FS_TICK)
        ax.set_title(lab[f], fontsize=S.FS_TITLE)
        S.light_grid(ax)
    axes[0].set_ylabel("Success ratio (greedy)")
    axes[0].legend(fontsize=S.FS_SMALL, title="Pooling", title_fontsize=S.FS_SMALL)
    axes[2].text(0.99, 0.97, "* Holm-adjusted p < 0.05\n   vs global pooling",
                 transform=axes[2].transAxes, ha="right", va="top", fontsize=S.FS_SMALL)
    S.panel_labels_outer(fig, axes, "abc")
    out(fig, "FigS14_pooling_detail")


FIGS = {"1": s1_per_library_heatmaps, "2": s2_nstart_ngain_grid,
        "3": s3_combination_forest, "3b": s3b_combination_forest_plain,
        "4": s4_mcnemar_matrix, "5": s5_seed_and_lodo,
        "6": s6_failure_anatomy, "7": s7_ddg, "8": s8_ranking_trajectories,
        "9": s9_calibration, "10": s10_cost, "11": s11_variance,
        "12": s12_model_comparison, "13": s13_missingness, "14": s14_pooling_per_model}


def main() -> int:
    global PREVIEW
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    PREVIEW = a.preview
    want = a.only.split(",") if a.only else list(FIGS)
    for k in want:
        k = k.strip()
        if not k:
            continue
        print(f"\nFigure S{k}")
        FIGS[k]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
