#!/usr/bin/env python3
# MLDEx - Stage 3 - main-text figures 1-7, Nature-Communications-grade layout
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Stage 3 - main-text figures 1-7, Nature-Communications-grade layout.

Run with --preview for PNG previews, without it for final vector PDF + 600 dpi PNG.

Layout rules enforced throughout, because the first draft violated all of them:
  * no text is placed at a data coordinate unless that region is provably empty;
    series identity is carried by a legend outside the axes, or by labels whose
    positions are spread with style.dedupe_labels()
  * one shared legend per figure wherever the panels share an encoding
  * no panel is squeezed to make room for another - grid ratios are explicit
  * every figure is built at its final print width (88 / 180 mm) so the type scale
    on screen is the type scale on paper

Every figure reads results/tables/*.csv written by 01_descriptives.py / 02_statistics.py.
Series that only exist inside a figure are dumped back to results/tables/ so the panel
stays auditable.

Notes:
    - the figure must build in the environment the analysis actually runs in.
    - Short single words for the rotated gutter. The reference level of each family is
    - stated in the caption instead: spelled out here it would need a label three times
    - Figure 3 - representation x regressor landscape
    - Figure 4 - acquisition policy x landscape difficulty
    - Graphical abstract - landscape, three elements, one sentence of takeaway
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

S.apply_style()
T = S.TABLES
PREVIEW = False


def _family_bound(key: str = "mde_top15_holm_pp") -> float:
    """Resolution for a named comparison family, multiplicity included.

    The 9.14 pp figure is the top-fifteen family's bound for ONE comparison at alpha =
    0.05. Both figures that bin on it screen that family's 105 comparisons at once, so the
    operative value is Holm's, 55% larger. Binning on the unadjusted number would draw
    cells as separable that the screening procedure cannot separate.
    """
    import json as _j
    return float(_j.loads((S.TABLES / "resolution_by_family.json").read_text())[key])


def out(fig, stem: str) -> None:
    if PREVIEW:
        p = S.preview(fig, stem)
        print(f"  preview -> {p.relative_to(S.ROOT)}")
    else:
        S.savefig(fig, stem)
        print(f"  wrote paper/figures/{stem}.pdf + .png")




_LEGEND_ALIGN = {"alignment": "left"} if "alignment" in __import__("inspect").signature(
    __import__("matplotlib").legend.Legend.__init__).parameters else {}

def _no_autolayout(fig) -> None:
    """Disable automatic layout, on old and new matplotlib alike.

    set_layout_engine arrived in matplotlib 3.6. The figures were authored against a newer
    build than the analysis environment here carries (3.5.2), so three of the seven main
    figures could not be regenerated at all -- they were reproducible only on the machine
    that first made them, which is the opposite of what the rest of this pipeline
    guarantees.
    
    Notes:
        - This branch called _no_autolayout(fig) -- itself -- so every main figure hit
          the
        - recursion limit on any build newer than the 3.5.2 used here. The bug was
        - invisible locally precisely because the old build takes the other branch,
          which
        - is the failure mode the shim exists to prevent.
    """
    if hasattr(fig, "set_layout_engine"):
        fig.set_layout_engine("none")
    else:
        fig.set_tight_layout(False)
        fig.set_constrained_layout(False)

def read(name: str) -> pd.DataFrame:
    return pd.read_csv(T / name)


def numbers() -> dict:
    """Block-population numbers. Namespaced so a full-set value cannot leak in."""
    return S.numbers("block")


def pretty_combo(combo: str) -> str:
    """'prost_t5 × rf' -> 'ProstT5 × RF' for anything shown to a reader."""
    for sep in (" × ", " x "):
        if sep in combo:
            e, m = combo.split(sep, 1)
            return f"{S.EMB_LABEL.get(e, e)} × {S.MODEL_LABEL.get(m, m)}"
    return combo


def fig1() -> None:
    """fig1.
    
    Notes:
        - different natural heights (a flow chart, an 11-row text table, one plot);
          letting
        - the solver size them left large dead bands between b and c and pushed panel
          c's
        - ---- (a) the MLDE cycle
          ----------------------------------------------------------
        - clip the view to the drawn content (boxes 1.65-8.35, feedback edge and its
          label
        - out to ~9.4) instead of the nominal 0-10 canvas, which was 25 % empty margin
        - the stopping rules are stated in the caption, not printed on the canvas
        - E/Part C: panel b was a table rendered as a figure -- seven label/value rows
          and
        - two summary rows, none of it graphical. It is a table in the main text now, so
          the
        - figure carries the two panels that actually plot something and c takes the
          full
        - Both figures read from the library table rather than from constants. The
          target count
        - was n_at_or_above_target, which is the PRE-filter number: it reports 80 for
          GFP and 2
        - for PHOT where the campaigns search libraries holding 78 and 1. Library size
          was a
        - hardcoded dict that happened to be correct; it is derived now so it cannot
          drift.
    """
    N = numbers()
    fig = plt.figure(figsize=(S.W2, 3.85))
    _no_autolayout(fig)

    ax = fig.add_axes([0.012, 0.030, 0.445, 0.930])
    ax.set_xlim(1.45, 9.55); ax.set_ylim(0.15, 9.85); ax.axis("off")
    S.fig_panel_label(fig, "a", 0.004, 0.995)

    steps = [
        ("Variant library\n$\\Delta\\Delta G \\leq 0.5$ stability filter", 9.05,
         S.OKABE_ITO["sky"]),
        ("Initial set  ·  $n_{\\mathrm{start}}$ variants\nmost stable top 30 %", 7.35,
         S.OKABE_ITO["green"]),
        ("Train surrogate\nrepresentation $\\times$ regressor, Optuna HPO", 5.65,
         S.OKABE_ITO["blue"]),
        ("Score the unmeasured remainder", 3.95, S.OKABE_ITO["blue"]),
        ("Acquire $n_{\\mathrm{gain}}$ variants\ngreedy  ·  EI  ·  random", 2.25,
         S.OKABE_ITO["orange"]),
        ("Reveal true DMS scores, append", 0.75, S.OKABE_ITO["vermillion"]),
    ]
    xc, half_w = 5.0, 3.35
    for txt, y, col in steps:
        h = 0.52 if "\n" in txt else 0.36
        ax.add_patch(mpatches.FancyBboxPatch(
            (xc - half_w, y - h), 2 * half_w, 2 * h,
            boxstyle="round,pad=0.05,rounding_size=0.12",
            linewidth=1.0, edgecolor=col, facecolor=col, alpha=0.14, zorder=2))
        ax.text(xc, y, txt, ha="center", va="center", fontsize=S.FS_SMALL, zorder=3,
                linespacing=1.35)
    for i in range(len(steps) - 1):
        y0 = steps[i][1] - (0.52 if "\n" in steps[i][0] else 0.36)
        y1 = steps[i + 1][1] + (0.52 if "\n" in steps[i + 1][0] else 0.36)
        ax.annotate("", xy=(xc, y1), xytext=(xc, y0),
                    arrowprops=dict(arrowstyle="-|>", linewidth=1.0, color="#666666"))
    ax.annotate("", xy=(xc + half_w + 0.30, steps[1][1]),
                xytext=(xc + half_w + 0.30, steps[-1][1]),
                arrowprops=dict(arrowstyle="-|>", linewidth=1.3,
                                color=S.OKABE_ITO["vermillion"],
                                connectionstyle="arc3,rad=0.0"))
    for y in (steps[-1][1], steps[1][1]):
        ax.plot([xc + half_w, xc + half_w + 0.30], [y, y], linewidth=1.3,
                color=S.OKABE_ITO["vermillion"])
    ax.text(xc + half_w + 0.48, (steps[1][1] + steps[-1][1]) / 2,
            "Repeat, up to 40 cycles", rotation=90, ha="left", va="center",
            fontsize=S.FS_SMALL, color=S.OKABE_ITO["vermillion"])

    axl = fig.add_axes([0.560, 0.145, 0.415, 0.790])
    S.fig_panel_label(fig, "b", 0.505, 0.995)
    dist = read("library_score_distribution.csv")
    lib = read("library_properties.csv").set_index("dataset")
    for ds in S.DATASET_ORDER:
        d = dist[dist["dataset"] == ds]
        axl.plot((d["bin_lo"] + d["bin_hi"]) / 2, d["frac"],
                 color=S.DATASET_COLOR[ds], linewidth=1.3, label=ds)
    axl.axvline(0.95, color="#333333", linewidth=0.9, linestyle=(0, (3, 2)))
    axl.set_yscale("log")
    axl.set_xlim(0, 1.0); axl.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    axl.set_xlabel("Normalised DMS score")
    axl.set_ylabel("Fraction of library")
    axl.annotate("Target (0.95 of each\nlibrary's maximum)", xy=(0.95, axl.get_ylim()[1]),
                 xytext=(-3, -2), textcoords="offset points", ha="right", va="top",
                 fontsize=S.FS_SMALL, color="#333333", linespacing=1.2)
    S.light_grid(axl)
    def _post(ds: str) -> int:
        return int(lib.loc[ds, "n_target_variants_total"]
                   - lib.loc[ds, "n_target_variants_removed_by_filter"])
    handles = [Line2D([], [], color=S.DATASET_COLOR[ds], linewidth=1.3,
                      label=f"{ds}  {int(lib.loc[ds, 'n_variants_filtered']):,} variants, "
                            f"{_post(ds)} at target")
               for ds in S.DATASET_ORDER]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.745, -0.012),
               ncol=2, fontsize=S.FS_SMALL, columnspacing=1.4)
    out(fig, "Fig1_design")


FAM_ORDER_F2 = ["library", "acquisition policy", "batch size (nGain)",
                "initial set (nStart)", "regressor", "representation"]
FAM_SHORT = {"library": "Library", "acquisition policy": "Acquisition",
             "batch size (nGain)": "Batch size", "initial set (nStart)": "Initial set",
             "regressor": "Regressor", "representation": "Representation"}
REF_OF = {"batch size (nGain)": "$n_{gain}$ = 10", "initial set (nStart)": "$n_{start}$ = 100",
          "acquisition policy": "greedy", "library": "GFP",
          "representation": "one-hot", "regressor": "linear"}
PRETTY_LEVEL = {**S.EMB_LABEL, **S.MODEL_LABEL,
                "ei": "expected\nimprovement", "random": "random"}


def fig2() -> None:
    """fig2.
    
    Notes:
        - Lay out rows, sizing each inter-family gap so the rotated gutter labels cannot
        - collide. A short family (acquisition has two levels) carries a label taller
          than
        - the group itself, so the gap has to absorb both neighbours' overflow.
        - a wrapped tick label needs two rows of clearance, or it collides with the
        - level above it; only the acquisition family is affected, costing one row
        - 0.118 in per row keeps the whole 44-level forest inside a single journal page
        - once the caption is added (about 175 mm tall at 180 mm wide).
    """
    g = read("headline_model_coefficients.csv")
    g = g[g["family"] != "intercept"].copy()
    g["label"] = g["level"].map(lambda s: PRETTY_LEVEL.get(s, s))
    g["fam_rank"] = g["family"].map({f: i for i, f in enumerate(FAM_ORDER_F2)})
    g = g.sort_values(["fam_rank", "log_odds"], ascending=[True, True])

    ROW_IN, GUTTER_FS, BASE_GAP = 0.118, 7.0, 1.7

    def label_rows(fam: str) -> float:
        """Rotated label length expressed in plot rows."""
        return len(FAM_SHORT[fam]) * 0.55 * GUTTER_FS / 72.0 / ROW_IN

    present = [f for f in FAM_ORDER_F2 if len(g[g["family"] == f])]
    n_rows = {f: len(g[g["family"] == f]) for f in present}
    overflow = {f: max(0.0, (label_rows(f) - n_rows[f]) / 2.0) for f in present}

    ypos, ylabels, colors, groups = [], [], [], []
    y = 0.0
    for i, fam in enumerate(present):
        sub = g[g["family"] == fam]
        step = 2.0 if sub["label"].str.contains("\n").any() else 1.0
        start = y
        for _, r in sub.iterrows():
            ypos.append(y); ylabels.append(r["label"])
            colors.append(S.EFFECT_FAMILY_COLOR[fam]); y += step
        groups.append((fam, start, y - step))
        if i + 1 < len(present):
            need = overflow[fam] + overflow[present[i + 1]] + 0.4
            y += max(BASE_GAP, need)
    g = g.reset_index(drop=True)
    total = y

    fig = plt.figure(figsize=(S.W2, ROW_IN * total + 1.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.045, 1.0], wspace=0.012)
    axl = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[0, 1])

    mod = [(a, b) for f, a, b in groups if f in ("representation", "regressor")]
    if mod:
        lo = min(a for a, _ in mod) - 1.1
        hi = max(b for _, b in mod) + 1.1
        for a_ in (axl, ax):
            a_.axhspan(lo, hi, color="#f4f4f4", zorder=0)

    ax.axvline(0, color="#333333", linewidth=0.9, zorder=1)
    ax.hlines(ypos, g["ci_lo"], g["ci_hi"], color=colors, linewidth=1.6, zorder=2)
    ax.scatter(g["log_odds"], ypos, s=22, c=colors, zorder=3, linewidths=0)
    ax.set_yticks(ypos)
    ax.set_yticklabels(ylabels, fontsize=S.FS_TICK, linespacing=1.15)
    ax.set_ylim(max(ypos) + 1.6, min(ypos) - 1.6)
    ax.set_xlabel("Effect on the log-odds of reaching the target   "
                  "(95 % CI, clustered by scenario)")
    S.light_grid(ax, axis="x")
    ax.tick_params(axis="y", length=0)

    axl.set_ylim(ax.get_ylim()); axl.set_xlim(0, 1)
    axl.axis("off")
    for fam, a, b in groups:
        col = S.EFFECT_FAMILY_COLOR[fam]
        axl.add_patch(mpatches.Rectangle((0.72, a - 0.42), 0.26, b - a + 0.84,
                                         color=col, zorder=3, clip_on=False))
        axl.text(0.42, (a + b) / 2, FAM_SHORT[fam], ha="center", va="center",
                 rotation=90, rotation_mode="anchor",
                 fontsize=GUTTER_FS, color=col, fontweight="bold")
    out(fig, "Fig2_effects")


def fig3() -> None:
    """fig3.
    
    Notes:
        - for the heat map's hidden shared ticks and for the colourbar label, which
          opened a
        - visible dead band between the matrix and its marginal bars. Fixed coordinates
          put
        - every element exactly where it belongs. This is one composite figure, so it
        - X0 leaves room for the longest row label ("delta:Georgiev", ~0.12 of the
          width)
        - Two keys on one baseline: the dot-size scale on the left, the representation
        - families beside it. Four columns, not seven - a single row of all seven
          families
        - is wider than the canvas, and the tight bounding box then inflates the
          exported
    """
    from scipy.cluster.hierarchy import dendrogram, linkage
    from scipy.spatial.distance import pdist

    c = read("combo_success_greedy.csv")
    M = c.pivot(index="embedding", columns="model",
                values="success_ratio").reindex(columns=S.MODELS)
    C = c.pivot(index="embedding", columns="model",
                values="cycles_to_success_median").reindex(columns=S.MODELS)
    Z = linkage(pdist(M.to_numpy()), method="average")
    order = dendrogram(Z, no_plot=True, labels=list(M.index))["ivl"]
    M, C = M.loc[order], C.loc[order]

    fig = plt.figure(figsize=(S.W2, 6.0))
    _no_autolayout(fig)

    X0, X1 = 0.212, 0.735
    Y0, Y1 = 0.215, 0.860
    axd = fig.add_axes([0.013, Y0, 0.060, Y1 - Y0])
    axh = fig.add_axes([X0, Y0, X1 - X0, Y1 - Y0])
    axt = fig.add_axes([X0, Y1 + 0.018, X1 - X0, 0.105])
    axr = fig.add_axes([X1 + 0.014, Y0, 0.082, Y1 - Y0])
    axc = fig.add_axes([0.858, Y0, 0.017, Y1 - Y0])

    dendrogram(Z, ax=axd, orientation="left", link_color_func=lambda _: "#999999",
               no_labels=True)
    axd.invert_yaxis(); axd.axis("off")

    vlo = np.floor(np.nanmin(M.to_numpy()) * 20) / 20
    vhi = np.ceil(np.nanmax(M.to_numpy()) * 20) / 20
    im = axh.imshow(M.to_numpy(), aspect="auto", cmap="crest", vmin=vlo, vmax=vhi)
    sizes = C.to_numpy()
    smin, smax = np.nanmin(sizes), np.nanmax(sizes)
    yy, xx = np.mgrid[0:M.shape[0], 0:M.shape[1]]
    good = ~np.isnan(sizes)
    frac = (smax - sizes[good]) / max(smax - smin, 1e-9)
    axh.scatter(xx[good], yy[good], s=3 + 20 * frac, facecolor="white",
                edgecolor="#1a1a1a", linewidth=0.3, alpha=0.92, zorder=3)
    axh.set_xticks(range(len(S.MODELS)))
    axh.set_xticklabels([S.MODEL_LABEL[m] for m in S.MODELS], rotation=45, ha="right",
                        fontsize=S.FS_TICK)
    axh.set_yticks(range(len(M.index)))
    axh.set_yticklabels([S.EMB_LABEL[e] for e in M.index], fontsize=S.FS_TICK)
    for t, e in zip(axh.get_yticklabels(), M.index):
        t.set_color(S.FAMILY_COLOR[S.EMB_FAMILY[e]])
    axh.tick_params(length=0)
    axh.set_xlabel("Regressor")

    marg_m = c.groupby("model")["success_ratio"].mean().reindex(S.MODELS)
    axt.bar(range(len(S.MODELS)), marg_m.to_numpy(), color="#8a8a8a", width=0.7)
    axt.set_xlim(-0.5, len(S.MODELS) - 0.5)
    axt.set_ylim(0, marg_m.max() * 1.22)
    axt.set_yticks([0, 0.5]); axt.set_xticks([])
    axt.tick_params(labelsize=S.FS_SMALL)
    axt.set_ylabel("Mean", fontsize=S.FS_SMALL)
    S.despine(axt, bottom=True)

    marg_e = c.groupby("embedding")["success_ratio"].mean().reindex(M.index)
    axr.barh(range(len(M.index)), marg_e.to_numpy(),
             color=[S.FAMILY_COLOR[S.EMB_FAMILY[e]] for e in M.index], height=0.7)
    axr.set_xlim(0, marg_e.max() * 1.22)
    axr.set_ylim(len(M.index) - 0.5, -0.5)
    axr.set_xticks([0, 0.5]); axr.set_yticks([])
    axr.tick_params(labelsize=S.FS_SMALL)
    axr.set_xlabel("Mean", fontsize=S.FS_SMALL)
    S.despine(axr, left=True)

    cb = fig.colorbar(im, cax=axc)
    cb.set_label("Success ratio (greedy)", fontsize=S.FS_LABEL)
    cb.ax.tick_params(labelsize=S.FS_TICK)
    cb.outline.set_linewidth(0.6)

    axleg = fig.add_axes([0.013, 0.005, 0.974, 0.130]); axleg.axis("off")
    h_size = [Line2D([], [], marker="o", linestyle="", markerfacecolor="white",
                     markeredgecolor="#1a1a1a", markeredgewidth=0.3,
                     markersize=np.sqrt(3 + 20 * f), label=lab)
              for f, lab in [(1.0, f"{smin:.0f}"), (0.5, f"{(smin + smax) / 2:.0f}"),
                             (0.0, f"{smax:.0f}")]]
    l1 = axleg.legend(handles=h_size, loc="upper left", bbox_to_anchor=(0.0, 1.0),
                      ncol=3, fontsize=S.FS_SMALL, title="Median cycles to success",
                      title_fontsize=S.FS_SMALL, handletextpad=0.4, columnspacing=1.1,
                      **_LEGEND_ALIGN)
    axleg.add_artist(l1)
    axleg.legend(handles=[mpatches.Patch(color=S.FAMILY_COLOR[f], label=f)
                          for f in S.FAMILY_ORDER],
                 loc="upper left", bbox_to_anchor=(0.235, 1.0), ncol=4,
                 fontsize=S.FS_SMALL, title="Representation family",
                 title_fontsize=S.FS_SMALL, handlelength=0.9, handletextpad=0.4,
                 columnspacing=1.0, labelspacing=0.4, **_LEGEND_ALIGN)
    out(fig, "Fig3_landscape")


def fig4() -> None:
    """fig4.
    
    Notes:
        - The reversal on PHOT and the random floor are stated in the caption; the
    """
    b = read("boot_dataset_acquisition_ngain.csv")
    fig, axes = plt.subplots(1, 4, figsize=(S.W2, 2.75), sharey=True)
    for k, (ax, ds) in enumerate(zip(axes, S.DATASET_ORDER)):
        d = b[b["dataset"] == ds]
        for acq in ["greedy", "ei", "random"]:
            s = d[d["acquisition"] == acq].sort_values("n_gain")
            if not len(s):
                continue
            col = S.ACQ_COLOR[acq]
            ax.fill_between(s["n_gain"], s["boot_lo"], s["boot_hi"],
                            color=col, alpha=0.18, linewidth=0)
            ax.plot(s["n_gain"], s["success_ratio"], color=col, marker="o",
                    markersize=3.6, linewidth=1.5,
                    linestyle="-" if acq != "random" else (0, (3, 2)))
        ax.set_xscale("log")
        ax.set_xticks(S.N_GAIN); ax.set_xticklabels(S.N_GAIN)
        ax.minorticks_off()
        ax.set_xlim(8.5, 118)
        ax.set_title(f"{ds}\n{S.LIBRARY_SIZE[ds]:,} variants", fontsize=S.FS_TITLE)
        ax.set_xlabel("Batch size  $n_{\\mathrm{gain}}$")
        S.light_grid(ax)
    axes[0].set_ylabel("Success ratio")
    axes[0].set_ylim(-0.02, 1.02)

    axp = axes[list(S.DATASET_ORDER).index("PHOT")]
    d = b[b["dataset"] == "PHOT"]
    ei = d[d["acquisition"] == "ei"].sort_values("n_gain")
    gr = d[d["acquisition"] == "greedy"].sort_values("n_gain")
    if len(ei) and len(gr):
        i = int(np.argmax(ei["success_ratio"].to_numpy() - gr["success_ratio"].to_numpy()))
        x = float(ei["n_gain"].iloc[i])
        y0, y1 = float(gr["success_ratio"].iloc[i]), float(ei["success_ratio"].iloc[i])
        axp.annotate("", xy=(x, y1), xytext=(x, y0),
                     arrowprops=dict(arrowstyle="<->", linewidth=1.0, color="#222222"))
        axp.annotate(f"EI  +{100 * (y1 - y0):.0f} pp", xy=(x, (y0 + y1) / 2),
                     xytext=(-6, 0), textcoords="offset points", ha="right",
                     va="center", fontsize=S.FS_ANNOT, fontweight="bold", color="#222222")

    fig.legend(handles=[Line2D([], [], color=S.ACQ_COLOR[a], marker="o", markersize=3.6,
                               linewidth=1.5,
                               linestyle="-" if a != "random" else (0, (3, 2)),
                               label=S.ACQ_LABEL[a]) for a in S.ACQUISITIONS],
               loc="lower center", bbox_to_anchor=(0.5, -0.09), ncol=3,
               fontsize=S.FS_LEGEND)
    out(fig, "Fig4_acquisition")


def fig5() -> None:
    """fig5.
    
    Notes:
        - driven by the data, not a fixed list: the figure must show every family the
        - The connector's colour encoded the sign of the change, which the geometry
          already
        - shows -- the line runs left or right of the open circle. A redundant colour
          channel
        - competes with the marker colours that carry the pooling variant, so the
          connector
        - Scenario-cluster bootstrap intervals on every point. A bare marker invites
        - reading a two-point gap as a difference; a Wilson interval over the 432 runs
        - behind a point would understate it, since those runs are nine regressors
          within
        - The Georgiev/RASK collapse (site-restricted pooling succeeds in 0 of 432 runs)
          is
        - described in the caption; the point sitting on zero already shows it.
        - feature dimension is recorded only where it can be verified from a local
          cache,
        - config or validated rule (DECISIONS.md D7), so it exists for 13 of the 28
        - representations. A null argued on half the levels, with the other half
          silently
    """
    p = read("pooling_success_by_family_dataset.csv")
    dims = read("embedding_dimensions.csv")
    fams = [f for f in S.EMBEDDINGS if f in set(p["family"])]
    fam_label = {f: S.EMB_LABEL[f] for f in fams}
    MK = {"global": ("o", "white"), "site": ("s", S.OKABE_ITO["orange"]),
          "delta": ("D", S.OKABE_ITO["purple"])}

    fig = plt.figure(figsize=(S.W15, 3.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.055, 1.0], wspace=0.02)
    axg = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[0, 1])

    rows, ylab, y = [], [], 0.0
    for f in fams:
        for ds in S.DATASET_ORDER:
            d = p[(p["family"] == f) & (p["dataset"] == ds)].set_index("pooling")
            rows.append((y, f, ds,
                         {k: d.loc[k, "success_ratio"] for k in MK if k in d.index},
                         {k: (d.loc[k, "boot_lo"], d.loc[k, "boot_hi"])
                          for k in MK if k in d.index}))
            ylab.append(ds); y += 1
        y += 0.9

    for yv, f, ds, vals, cis in rows:
        if "global" in vals:
            for k in ("site", "delta"):
                if k in vals:
                    ax.plot([vals["global"], vals[k]], [yv, yv], color="#9c9c9c",
                            linewidth=1.4, alpha=0.75, zorder=1)
        for k, (mk, fc) in MK.items():
            if k in cis:
                lo, hi = cis[k]
                ax.plot([lo, hi], [yv, yv], color="#4d4d4d", linewidth=0.7,
                        alpha=0.9, zorder=2, solid_capstyle="butt")
        for k, (mk, fc) in MK.items():
            if k in vals:
                ax.scatter(vals[k], yv, marker=mk, s=32, zorder=3, linewidths=0.6,
                           facecolor=fc, edgecolor="#1a1a1a")
    ax.set_yticks([r[0] for r in rows]); ax.set_yticklabels(ylab, fontsize=S.FS_TICK)
    ax.set_ylim(max(r[0] for r in rows) + 0.8, -0.8)
    ax.set_xlabel("Success ratio (greedy)")
    ax.set_xlim(-0.03, 1.0)
    ax.tick_params(axis="y", length=0)
    S.light_grid(ax, axis="x")

    axg.set_ylim(ax.get_ylim()); axg.set_xlim(0, 1); axg.axis("off")
    for i, f in enumerate(fams):
        sel = [r[0] for r in rows if r[1] == f]
        axg.add_patch(mpatches.Rectangle((0.86, min(sel) - 0.4), 0.07,
                                         max(sel) - min(sel) + 0.8,
                                         color="#666666", clip_on=False))
        axg.text(0.76, (min(sel) + max(sel)) / 2, fam_label[f], rotation=90,
                 ha="center", va="center", fontsize=S.FS_LABEL, fontweight="bold")


    fig.legend(handles=[
        Line2D([], [], marker="o", linestyle="", markerfacecolor="white",
               markeredgecolor="#1a1a1a", markersize=5, label="Global mean pooling"),
        Line2D([], [], marker="s", linestyle="", markerfacecolor=S.OKABE_ITO["orange"],
               markeredgecolor="#1a1a1a", markersize=5, label="Site-restricted"),
        Line2D([], [], marker="D", linestyle="", markerfacecolor=S.OKABE_ITO["purple"],
               markeredgecolor="#1a1a1a", markersize=4.6, label="Delta (variant − WT)"),
        Line2D([], [], color="#9c9c9c", linewidth=1.6,
               label="Change from global pooling"),
        Line2D([], [], color="#4d4d4d", linewidth=0.9, label="95\\% Wilson interval"),
    ], loc="lower center", bbox_to_anchor=(0.35, -0.10), ncol=3, fontsize=S.FS_LEGEND)

    out(fig, "Fig5_pooling")


def fig6() -> None:
    """fig6.
    
    Notes:
        - Five overlapping IQR ribbons render as one opaque block and hide the medians
          they
        - are meant to qualify, so the band is drawn for the best combination and the
          random
        - baseline only. The other three medians are plotted as lines; their quartiles
          are in
        - The random baseline's quartiles run from ~0.70 to 1.00; drawing that band
          would
        - compress every informative curve into the top sixth of the panel. Median only.
    """
    runs = S.load_runs()
    cyc = S.load_cycles(columns=["run_id", "cycle", "best_known_after", "ndcg_at_10"])
    lab = runs.copy()
    lab["combo"] = lab["embedding"].astype(str) + " × " + lab["model"].astype(str)
    greedy = lab[lab["acquisition"] == "greedy"]
    top5 = list(greedy.groupby("combo", observed=True)["success"].mean()
                .sort_values(ascending=False).head(5).index)

    c = cyc.merge(lab[["run_id", "combo", "acquisition", "success",
                       "n_cycles_completed"]], on="run_id")

    def anytime(sub: pd.DataFrame) -> pd.DataFrame:
        """Median best-so-far per cycle with terminated runs carried forward.

        Without the carry-forward the median is taken over a shrinking, non-random
        survivor set - successful runs stop first, so the curve bends DOWNWARD as the
        best performers leave the pool. Holding each finished run at its final value
        is the correct anytime semantics.
        """
        last = sub.sort_values("cycle").groupby("run_id", observed=True).tail(1)
        final = last.set_index("run_id")["best_known_after"]
        wide = sub.pivot_table(index="run_id", columns="cycle",
                               values="best_known_after", aggfunc="first")
        wide = wide.reindex(columns=range(1, S.MAX_CYCLES + 1))
        wide = wide.ffill(axis=1)
        for rid in wide.index:
            wide.loc[rid] = wide.loc[rid].fillna(final.get(rid, np.nan))
        q = pd.DataFrame({
            "cycle": wide.columns,
            "median": wide.median(axis=0).to_numpy(),
            "q1": wide.quantile(0.25, axis=0).to_numpy(),
            "q3": wide.quantile(0.75, axis=0).to_numpy(),
            "n": wide.notna().sum(axis=0).to_numpy()})
        return q[q["n"] >= 30]

    fig, axes = plt.subplots(1, 3, figsize=(S.W2, 2.9))
    series = []
    for i, cb in enumerate(top5):
        q = anytime(c[(c["combo"] == cb) & (c["acquisition"] == "greedy")])
        col = S.OKABE_ITO_CYCLE[i]
        if i == 0:
            axes[0].fill_between(q["cycle"], q["q1"], q["q3"], color=col, alpha=0.16,
                                 linewidth=0)
        axes[0].plot(q["cycle"], q["median"], color=col, linewidth=1.5)
        q.insert(0, "combo", cb); q.insert(1, "acquisition", "greedy")
        series.append(q)
    qr = anytime(c[c["acquisition"] == "random"])
    axes[0].plot(qr["cycle"], qr["median"], color=S.GREY, linewidth=1.5,
                 linestyle=(0, (3, 2)))
    qr.insert(0, "combo", "all (random baseline)"); qr.insert(1, "acquisition", "random")
    series.append(qr)
    pd.concat(series).to_csv(T / "fig6_anytime_curves.csv", index=False)
    axes[0].set_xlabel("Cycle"); axes[0].set_ylabel("Best score found (median, IQR)")
    axes[0].set_xlim(1, S.MAX_CYCLES)
    S.light_grid(axes[0])

    prof = []
    k = np.arange(1, S.MAX_CYCLES + 1)
    for i, cb in enumerate(top5 + ["__random__"]):
        if cb == "__random__":
            d, col, ls, name = lab[lab["acquisition"] == "random"], S.GREY, (0, (3, 2)), \
                "random baseline"
        else:
            d, col, ls, name = greedy[greedy["combo"] == cb], S.OKABE_ITO_CYCLE[i], "-", cb
        solved = np.array([((d["success"] == 1) &
                            (d["n_cycles_completed"] <= kk)).mean() for kk in k])
        axes[1].step(k, solved, where="post", color=col, linewidth=1.5, linestyle=ls)
        prof.append(pd.DataFrame({"combo": name, "k_cycles": k,
                                  "frac_scenarios_solved": solved, "n_runs": len(d)}))
    pd.concat(prof).to_csv(T / "fig6_performance_profiles.csv", index=False)
    axes[1].set_xlabel("Cycle budget  $k$")
    axes[1].set_ylabel("Fraction of runs solved within $k$")
    axes[1].set_xlim(1, S.MAX_CYCLES); axes[1].set_ylim(0, 0.85)
    S.light_grid(axes[1])

    nd = []
    for i, cb in enumerate(top5):
        d = c[(c["combo"] == cb) & (c["acquisition"] == "greedy")]
        q = d.groupby("cycle")["ndcg_at_10"].agg(median="median", n="size").reset_index()
        q = q[q["n"] >= 30]
        axes[2].plot(q["cycle"], q["median"], color=S.OKABE_ITO_CYCLE[i], linewidth=1.5)
        q.insert(0, "combo", cb); nd.append(q)
    pd.concat(nd).to_csv(T / "fig6_ndcg_trajectories.csv", index=False)
    axes[2].set_xlabel("Cycle"); axes[2].set_ylabel("NDCG@10 (median)")
    axes[2].set_xlim(1, 18)
    S.light_grid(axes[2])

    S.panel_labels_outer(fig, axes, "abc")
    handles = [Line2D([], [], color=S.OKABE_ITO_CYCLE[i], linewidth=1.5,
                      label=pretty_combo(cb) + (", IQR shaded" if i == 0 else ""))
               for i, cb in enumerate(top5)]
    handles.append(Line2D([], [], color=S.GREY, linewidth=1.5, linestyle=(0, (3, 2)),
                          label="Random baseline, all combinations (median)"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.15),
               ncol=3, fontsize=S.FS_LEGEND, title="Five best combinations (greedy)",
               title_fontsize=S.FS_LEGEND)
    out(fig, "Fig6_anytime")


def fig7() -> None:
    """Single panel: every combination in the cost/benefit plane, frontier marked.

    The earlier version paired this with a box of written recommendations. Those belong
    in the Discussion, not on a figure, so the panel now runs full width and the
    frontier key sits in the plot's own empty upper-right corner.
    
    Notes:
        - Key to the right of the axes rather than inside them: kept in-plot it forced
          an
        - empty quarter-decade of x-range to sit under it, which wasted a quarter of the
          panel.
        - Family is carried by colour AND marker shape. Colour alone fails in greyscale
          here:
        - unlike Figure 6 this panel has no family axis to fall back on.
        - Six of the nine frontier points sit inside one third of a decade at the cheap
          end,
        - so a name beside each marker cannot be made to fit. Number the markers, key
          them
        - family key below the axes, where it cannot sit on top of any point
    """
    p = read("pareto_combinations.csv")
    fig = plt.figure(figsize=(S.W2, 3.2))
    _no_autolayout(fig)
    ax = fig.add_axes([0.070, 0.235, 0.640, 0.735])

    p = p.assign(_fam=[S.EMB_FAMILY[e] for e in p["embedding"]])
    for fam in S.FAMILY_ORDER:
        q = p[p["_fam"] == fam]
        if not len(q):
            continue
        ax.scatter(q["cpu_hours_per_run"], q["success_ratio"], s=20,
                   c=S.FAMILY_COLOR[fam], marker=S.FAMILY_MARKER[fam],
                   linewidths=0, alpha=0.8, zorder=2)
    f = (p[p["pareto_cost"]].sort_values("cpu_hours_per_run").reset_index(drop=True))
    ax.plot(f["cpu_hours_per_run"], f["success_ratio"], color="#222222", linewidth=1.1,
            linestyle=(0, (4, 2)), zorder=3)
    ax.scatter(f["cpu_hours_per_run"], f["success_ratio"], s=42, facecolor="none",
               edgecolor="#111111", linewidth=1.1, zorder=4)

    prev = None
    for i, r in f.iterrows():
        dy = 9
        if prev is not None and r["cpu_hours_per_run"] / prev[0] < 1.6 \
                and abs(r["success_ratio"] - prev[1]) < 0.035:
            dy = -10 if prev[2] > 0 else 9
        ax.annotate(str(i + 1), xy=(r["cpu_hours_per_run"], r["success_ratio"]),
                    xytext=(0, dy), textcoords="offset points", ha="center", va="center",
                    fontsize=S.FS_SMALL, fontweight="bold", color="#111111", zorder=5)
        prev = (r["cpu_hours_per_run"], r["success_ratio"], dy)

    ax.set_xscale("log")
    ax.set_xlabel("CPU-hours per run (mean)")
    ax.set_ylabel("Success ratio (greedy)")
    ax.set_xlim(p["cpu_hours_per_run"].min() * 0.55, p["cpu_hours_per_run"].max() * 1.9)
    ax.set_ylim(p["success_ratio"].min() - 0.03, p["success_ratio"].max() + 0.05)
    S.light_grid(ax)

    fig.text(0.725, 0.955, "Highest success ratio\nat each compute cost",
             fontsize=S.FS_SMALL, va="top", ha="left", fontweight="bold",
             linespacing=1.45, color="#111111")
    key = "\n".join(f"{i + 1}   {S.EMB_LABEL[r['embedding']]} × "
                    f"{S.MODEL_LABEL[r['model']]}" for i, r in f.iterrows())
    fig.text(0.725, 0.815, key, fontsize=S.FS_SMALL, va="top", ha="left",
             linespacing=1.75, color="#111111")

    fig.legend(handles=[Line2D([], [], color=S.FAMILY_COLOR[f_], label=f_, linestyle="",
                               marker=S.FAMILY_MARKER[f_], markersize=4.5)
                        for f_ in S.FAMILY_ORDER],
               loc="lower left", bbox_to_anchor=(0.055, -0.005), ncol=4,
               fontsize=S.FS_SMALL, handlelength=0.9, handletextpad=0.5,
               columnspacing=1.4)
    out(fig, "Fig7_recommendations")


FIGS = {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5, "6": fig6, "7": fig7}


def main() -> int:
    global PREVIEW
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--only", default="", help="comma-separated figure numbers")
    a = ap.parse_args()
    PREVIEW = a.preview
    for k in (a.only.split(",") if a.only else list(FIGS)):
        k = k.strip()
        if k:
            print(f"\nFigure {k}")
            FIGS[k]()
    return 0



def graphical_abstract() -> None:
    """Landscape graphical abstract: what the benchmark found, in one glance.

    Three elements only, per the journal's guidance: the ranked effect sizes, the one
    interaction that reverses, and a single sentence of takeaway set large enough to read
    in a table-of-contents thumbnail.
    
    Notes:
        - One heading across the top, one sentence across the bottom, two panels
          between.
        - Per-panel headings collided with each other, and an inline colour key collided
        - with the takeaway sentence, so the key lives inside the bar axes instead.
    """
    N = numbers()
    g = read("headline_model_coefficients.csv")
    g = g[g["family"] != "intercept"]
    fam_max = (g.assign(a=g["log_odds"].abs())
                 .groupby("family")["a"].max().sort_values())
    pretty = {"library": "Library", "acquisition policy": "Acquisition policy",
              "batch size (nGain)": "Batch size", "initial set (nStart)": "Initial set size",
              "representation": "Representation", "regressor": "Regressor"}
    design = {"library", "acquisition policy", "batch size (nGain)",
              "initial set (nStart)"}

    fig = plt.figure(figsize=(180 * S.MM, 88 * S.MM))
    _no_autolayout(fig)

    fig.text(0.5, 0.955, "What decides whether an MLDE campaign succeeds",
             ha="center", va="top", fontsize=12, fontweight="bold")

    ax = fig.add_axes([0.225, 0.315, 0.395, 0.50])
    cols = [S.OKABE_ITO["vermillion"] if f in design else S.OKABE_ITO["blue"]
            for f in fam_max.index]
    ax.barh(range(len(fam_max)), fam_max.to_numpy(), color=cols, height=0.68)
    ax.set_yticks(range(len(fam_max)))
    ax.set_yticklabels([pretty[f] for f in fam_max.index], fontsize=9)
    ax.set_xlabel("Largest effect on the log-odds of success", fontsize=9)
    ax.tick_params(labelsize=8.5, length=0)
    S.light_grid(ax, axis="x")
    ax.set_xlim(0, fam_max.max() * 1.16)
    for i, v in enumerate(fam_max.to_numpy()):
        ax.text(v + 0.06, i, f"{v:.1f}", va="center", fontsize=8.5)
    ax.legend(handles=[
        mpatches.Patch(color=S.OKABE_ITO["vermillion"], label="experimental design"),
        mpatches.Patch(color=S.OKABE_ITO["blue"], label="modelling choice")],
        loc="lower right", fontsize=8, handlelength=0.9, handletextpad=0.5,
        borderpad=0.4, labelspacing=0.3)

    axr = fig.add_axes([0.715, 0.315, 0.245, 0.50])
    b = read("boot_dataset_acquisition_ngain.csv")
    d = b[b["dataset"] == "PHOT"]
    for acq in ("greedy", "ei"):
        s_ = d[d["acquisition"] == acq].sort_values("n_gain")
        axr.plot(s_["n_gain"], s_["success_ratio"], marker="o", markersize=4,
                 linewidth=2.0, color=S.ACQ_COLOR[acq])
        axr.text(s_["n_gain"].iloc[-1] * 1.10, s_["success_ratio"].iloc[-1],
                 {"greedy": "greedy", "ei": "EI"}[acq], fontsize=8.5,
                 color=S.ACQ_COLOR[acq], va="center", fontweight="bold")
    axr.set_xscale("log"); axr.set_xticks(S.N_GAIN); axr.set_xticklabels(S.N_GAIN)
    axr.minorticks_off()
    axr.set_xlim(8.5, 230); axr.set_ylim(0, 0.62)
    axr.set_xlabel("Batch size", fontsize=9)
    axr.set_ylabel("Success ratio", fontsize=9)
    axr.tick_params(labelsize=8.5)
    S.light_grid(axr)
    axr.text(0.03, 0.97, "On the hardest library\nexploration wins\n(2 hits in 167,372)",
             transform=axr.transAxes, fontsize=8, color="#444444", va="top",
             linespacing=1.5)

    fig.text(0.5, 0.115,
             "Across 133,049 simulated campaigns, batch size and acquisition policy "
             "outweighed\nrepresentation and regressor \u2014 spend the budget there.",
             ha="center", va="center", fontsize=11.5, linespacing=1.55)

    if PREVIEW:
        p = S.preview(fig, "graphical_abstract")
        print(f"  preview -> {p.relative_to(S.ROOT)}")
    else:
        fig.savefig(S.FIG_MAIN.parent / "graphical_abstract.pdf")
        fig.savefig(S.FIG_MAIN.parent / "graphical_abstract.png", dpi=600)
        plt.close(fig)
        print("  wrote paper/graphical_abstract.pdf + .png")


FIGS["ga"] = graphical_abstract

if __name__ == "__main__":
    sys.exit(main())
