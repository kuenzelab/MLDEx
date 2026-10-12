# MLDEx - Figures for the MLDEx paper
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Figures for the MLDEx paper.

Reads only CSVs written by ``mldex_final_tables.py`` / ``mldex_extra_tables.py`` /
``mldex_config_guide.py`` (``results/derived/final``), so it needs matplotlib and
seaborn but not parquet or statsmodels. The visual system (Okabe-Ito palettes, family
colours and markers, type scale, panel letters, vector PDF + 600 dpi PNG export) is the old
``mldex/analysis/style.py`` loaded unchanged, so the two papers look like one project.

    main:  fig1_design  fig2_transfer  fig3_budget  fig4_plm  fig5_default  fig6_guide
    SI:    figS1_combo_by_library  figS2_budget_by_library  figS3_start_contamination
           figS4_heterogeneity  figS5_factor_sd

Author: Raj
License: MIT
"""
import importlib.util
import os
import zlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "s16style", os.path.join(HERE, "..", "src", "mldex", "analysis", "style.py"))
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
S.apply_style()

D = os.path.join(HERE, "..", "results", "derived", "final")
PREVIEW = os.path.join(HERE, "..", "results", "previews")
os.makedirs(PREVIEW, exist_ok=True)
OI = S.OKABE_ITO
TYPE_COLOR = {"combinatorial": OI["blue"], "substitution": OI["orange"]}
MODEL_COLOR = OI["blue"]
EXPER_COLOR = OI["vermillion"]


def rng(stem: str) -> "np.random.Generator":
    """A generator seeded from the figure's own name.

    Notes:
        - A single module-level generator made every draw depend on which other figures had
          already run in the same process, so re-rendering one figure moved the jitter in it
          and the bootstrap interval in another. Seeding per figure makes each one
          reproducible on its own and the whole set reproducible in any order.
    """
    return np.random.default_rng(zlib.crc32(stem.encode()) ^ 7)


FACT_LABEL = {"representation": "representation", "regressor": "regressor",
              "acquisition": "acquisition", "batch": "batch size", "n_start": "initial set"}
FACT_ORDER = ["representation", "regressor", "acquisition", "batch", "n_start"]
LIB_LABEL = {"GB1pairs": "GB1 pairs", "PARD3b": "ParD3b", "PARD3": "ParD3", "GCN4": "GCN4",
             "STAB1": "STAB1", "STAB2": "STAB2"}
MODEL_LABEL = S.MODEL_LABEL


def lib(l):
    return LIB_LABEL.get(l, l)


def T(name, **kw):
    return pd.read_csv(os.path.join(D, name), **kw)


def save(fig, stem, si=False):
    fig.savefig(os.path.join(PREVIEW, f"{stem}.png"), dpi=200)
    S.savefig(fig, stem, si=si)
    print("wrote", stem, flush=True)


def lib_table():
    t = T("T0_libraries.csv", index_col=0)
    return t.sort_values("n_variants")


def type_dot_legend(ax, loc="lower right"):
    h = [Line2D([], [], marker="o", ls="", color=TYPE_COLOR[k], label=k)
         for k in ("combinatorial", "substitution")]
    ax.legend(handles=h, loc=loc, handletextpad=0.2)


# ------------------------------------------------------------------ Figure 1
def fig1():
    r = rng("fig1")
    t = lib_table()
    sn = T("E3_start_contamination.csv")
    fig = plt.figure(figsize=(S.W2, 66 * S.MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.1, 1.0])
    ax = fig.add_subplot(gs[0])
    y = np.arange(len(t))
    ax.barh(y, t["n_variants"], color=[TYPE_COLOR[k] for k in t["type"]], height=0.72)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels([lib(l) for l in t.index])
    ax.set_xlim(1e3, 2e6)
    ax.set_xlabel("variants in library")
    for yi, (n, p, s) in enumerate(zip(t["n_variants"], t["n_primary_targets"],
                                       t["n_secondary_targets"])):
        ax.text(n * 1.18, yi, f"{p}  |  {s}", va="center", fontsize=S.FS_SMALL)
    ax.text(0.99, 1.012, "targets: top 0.1%  |  0.95·max", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=S.FS_SMALL, color="#444")
    type_dot_legend(ax, "lower right")
    S.light_grid(ax, "x")
    S.panel_label(ax, "a", dx=-0.22)

    ax = fig.add_subplot(gs[1])
    ax.axis("off")
    rows = [("libraries", "16", OI["black"]), ("representations", "28", OI["blue"]),
            ("regressors", "8", OI["green"]),
            ("acquisition policies", "3", OI["vermillion"]),
            ("initial sets", "100 · 200 · 500 · 1000", OI["purple"]),
            ("batch sizes", "10 · 20 · 50 · 100", OI["orange"]),
            ("seeds", "3", "#555555")]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    y0 = 0.93
    for i, (k, v, c) in enumerate(rows):
        yy = y0 - i * 0.092
        ax.add_patch(Rectangle((0.0, yy - 0.032), 0.035, 0.064, color=c, lw=0))
        ax.text(0.07, yy, k, va="center", fontsize=S.FS_TICK)
        ax.text(0.99, yy, v, va="center", ha="right", fontsize=7.4, fontweight="bold")
    ax.plot([0, 1], [0.30, 0.30], color="#999", lw=0.6)
    ax.text(0.0, 0.245, "516,096 campaigns designed", fontsize=7.6, va="center")
    ax.text(0.0, 0.185, "557,143 run, 41,075 of them GP", fontsize=7.6, va="center")
    ax.text(0.0, 0.10, "endpoint: a top-0.1% variant\nfound within A acquired assays",
            fontsize=7.6, va="center", linespacing=1.25)
    S.panel_label(ax, "b", dx=-0.02)

    ax = fig.add_subplot(gs[2])
    for l, d in sn.groupby("dataset"):
        jit = np.exp(r.normal(0, 0.035, len(d)))
        ax.plot(d["n_start"] * jit, 100 * d["prim_at_start"], "o", color=S.LIGHT_GREY, ms=3.0,
                mew=0, zorder=1)
    pooled = sn.groupby("n_start")["prim_at_start"].mean()
    xs = np.array(sorted(sn["n_start"].unique()))
    grid = np.linspace(100, 1000, 100)
    ax.plot(grid, 100 * (1 - 0.999 ** grid), color=OI["blue"], lw=1.6,
            label=r"$1-0.999^{\,n_{\mathrm{start}}}$")
    ax.plot(xs, 100 * pooled.reindex(xs), "o", color=OI["black"], ms=4.5, zorder=3,
            label="mean of 16 libraries")
    ax.set_xscale("log")
    ax.set_xlabel("initial set size")
    ax.set_ylabel("runs whose starting set already\nholds a target (%)")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(v) for v in xs])
    ax.minorticks_off()
    ax.set_ylim(0, 75)
    ax.legend(loc="upper left", fontsize=S.FS_SMALL + 0.5)
    S.light_grid(ax)
    S.panel_label(ax, "c", dx=-0.2)
    save(fig, "fig1_design")


# ------------------------------------------------------------------ Figure 2
def fig2():
    fs = T("T1_factor_sd_by_library.csv")
    fs = fs[fs["endpoint"] == "prim_at_400"]
    w = fs.pivot(index="dataset", columns="factor", values="sd")[FACT_ORDER]
    size = T("T0_libraries.csv", index_col=0)["n_variants"]
    typ = T("T0_libraries.csv", index_col=0)["type"]
    dom = w.idxmax(axis=1)
    order = sorted(w.index, key=lambda l: (FACT_ORDER.index(dom[l]), size[l]))
    w = w.loc[order]
    ag = T("T3_between_library_agreement.csv")
    lo = T("T4_lolo.csv")

    fig = plt.figure(figsize=(S.W2, 108 * S.MM))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 0.92, 0.92], height_ratios=[0.9, 1.1])
    ax = fig.add_subplot(gs[:, 0])
    im = ax.imshow(w.to_numpy(), aspect="auto", cmap=S.SEQ_CMAP, vmin=0, vmax=0.30)
    ax.set_xticks(range(5))
    ax.set_xticklabels([FACT_LABEL[f] for f in FACT_ORDER], rotation=40, ha="right")
    ax.set_yticks(range(len(w)))
    ax.set_yticklabels([lib(l) for l in w.index])
    for tick, l in zip(ax.get_yticklabels(), w.index):
        tick.set_color(TYPE_COLOR[typ[l]])
    for i, l in enumerate(w.index):
        for j, f in enumerate(FACT_ORDER):
            v = w.loc[l, f]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.3,
                    color="white" if v > 0.17 else "#222")
        j = FACT_ORDER.index(dom[l])
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=OI["vermillion"], lw=1.4))
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.06, pad=0.02, shrink=0.8)
    cb.set_label("between-level SD of success", fontsize=S.FS_SMALL + 0.5)
    cb.ax.tick_params(labelsize=S.FS_SMALL)
    S.panel_label(ax, "a", dx=-0.34, dy=1.05)

    ax = fig.add_subplot(gs[0, 1:])
    a4 = ag[ag["endpoint"] == "prim_at_400"].set_index("factor")
    a1 = ag[ag["endpoint"] == "prim_at_100"].set_index("factor")
    names = [("batch", "batch size"), ("n_start", "initial set"), ("regressor", "regressor"),
             ("family", "representation family"), ("representation", "representation (28)")]
    names = [n for n in names if n[0] in a4.index]
    names = sorted(names, key=lambda n: a4.loc[n[0], "median_rho"])
    for i, (k, lab) in enumerate(names):
        c = EXPER_COLOR if k in ("batch", "n_start") else MODEL_COLOR
        r = a4.loc[k]
        ax.barh(i, r["median_rho"], color=c, height=0.62, alpha=0.9)
        ax.plot([r["q25"], r["q75"]], [i, i], color="black", lw=1.1)
        ax.plot(a1.loc[k, "median_rho"], i, "D", mfc="white", mec="black", ms=4.2, zorder=4)
        ax.text(1.02, i, f"{r['median_rho']:.2f}", va="center", fontsize=S.FS_SMALL + 0.5,
                clip_on=False)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([n[1] for n in names])
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("rank agreement between two libraries (Spearman ρ)")
    ax.axvline(0, color="black", lw=0.6)
    S.light_grid(ax, "x")
    h = [Rectangle((0, 0), 1, 1, color=MODEL_COLOR), Rectangle((0, 0), 1, 1, color=EXPER_COLOR),
         Line2D([], [], marker="D", ls="", mfc="white", mec="black")]
    ax.legend(h, ["modelling choice", "experimental choice", "100-assay budget (diamond)"],
              loc="upper center", bbox_to_anchor=(0.46, -0.30), ncol=3,
              fontsize=S.FS_SMALL + 0.5, columnspacing=1.0, handletextpad=0.4)
    S.panel_label(ax, "b", dx=-0.30, dy=1.08)

    for k, (ep, ttl, letter) in enumerate([("prim_at_100", "100 assays", "c"),
                                           ("prim_at_400", "400 assays", "d")]):
        ax = fig.add_subplot(gs[1, 1 + k])
        d = lo[lo["endpoint"] == ep].set_index("held_out")
        d = d.loc[[l for l in w.index if l in d.index]].sort_values("oracle")
        y = np.arange(len(d))
        ax.hlines(y, d["median_combo"], d["oracle"], color=S.LIGHT_GREY, lw=1.0, zorder=1)
        ax.plot(d["oracle"], y, "D", mfc="white", mec=OI["black"], ms=3.8, zorder=3,
                label="best in library")
        ax.plot(d["median_combo"], y, "s", color=S.GREY, ms=3.6, zorder=3, label="median combination")
        ax.plot(d["picked_success"], y, "o", color=OI["blue"], ms=4.4, zorder=4,
                label="picked on the other 15")
        ax.set_yticks(y)
        ax.set_yticklabels([lib(l) for l in d.index] if k == 0 else [], fontsize=6.4)
        ax.set_xlim(-0.02, 1.07)
        ax.set_xlabel("success within budget")
        S.light_grid(ax, "x")
        if k == 0:
            hh, ll = ax.get_legend_handles_labels()
            fig.legend(hh, ll, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=3,
                       fontsize=S.FS_SMALL + 0.5)
        S.panel_label(ax, letter, dx=-0.30 if k == 0 else -0.06, dy=1.08)
    save(fig, "fig2_transfer")


# ------------------------------------------------------------------ Figure 3
def fig3():
    cv = T("T5_budget_curves.csv")
    cx = T("T5_crossover.csv").set_index("dataset")
    typ = T("T0_libraries.csv", index_col=0)["type"]
    ctr = T("T5_contrasts.csv")
    bcol = {10: OI["blue"], 20: OI["green"], 50: OI["orange"], 100: OI["vermillion"]}

    fig = plt.figure(figsize=(S.W2, 100 * S.MM))
    gs = fig.add_gridspec(2, 2)
    ax = fig.add_subplot(gs[0, 0])
    p = cv[cv["dataset"] == "POOLED"]
    for ng, d in p.groupby("n_gain"):
        d = d[d["budget"] <= 800]
        ax.plot(d["budget"], 100 * d["success"], "-o", ms=2.2, lw=1.3, color=bcol[ng],
                label=f"{ng}")
    ax.axvline(100, color="black", lw=0.6, ls=":")
    ax.set_xlabel("acquired assays")
    ax.set_ylabel("campaigns reaching a\ntop-0.1% variant (%)")
    ax.set_xlim(0, 800)
    ax.set_ylim(0, 100)
    ax.legend(title="assays per round", ncol=2, loc="lower right", fontsize=S.FS_SMALL + 0.5,
              title_fontsize=S.FS_SMALL + 0.5)
    S.light_grid(ax)
    S.panel_label(ax, "a", dx=-0.2)

    ax = fig.add_subplot(gs[0, 1])
    b = cv[cv["budget"].isin([100, 200, 300, 400]) & cv["n_gain"].isin([10, 100])]
    piv = b.pivot_table(index=["dataset", "budget"], columns="n_gain", values="success")
    piv["d"] = 100 * (piv[10] - piv[100])
    for l in cx.index:
        if l == "POOLED":
            continue
        d = piv.loc[l]["d"]
        ax.plot(d.index, d.values, color=TYPE_COLOR[typ[l]], lw=0.8, alpha=0.65)
    dp = piv.loc["POOLED"]["d"]
    ax.plot(dp.index, dp.values, "-o", color="black", lw=2.0, ms=4, label="pooled", zorder=5)
    ax.axhline(0, color="black", lw=0.7)
    ax.axvline(100, color="black", lw=0.6, ls=":")
    ax.set_xlabel("acquired assays")
    ax.set_ylabel("batch 10 minus batch 100\n(percentage points)")
    ax.set_xticks([100, 200, 300, 400])
    S.light_grid(ax)
    h = [Line2D([], [], color=TYPE_COLOR[k], lw=1.2, label=k) for k in TYPE_COLOR]
    h.append(Line2D([], [], color="black", lw=2, marker="o", ms=4, label="pooled"))
    ax.legend(handles=h, loc="lower left", fontsize=S.FS_SMALL + 0.5)
    S.panel_label(ax, "b", dx=-0.2)

    ax = fig.add_subplot(gs[1, 0])
    es = T("T5_early_stop.csv")
    for ng, d in es.groupby("n_gain"):
        ax.plot(d["budget"], 100 * d["stopped_early_without_target"], "-o", ms=3.5, lw=1.5,
                color=bcol[ng], label=f"{ng}")
    ax.axvspan(0, 100, color=S.LIGHT_GREY, alpha=0.5, lw=0)
    ax.set_xlim(0, 420)
    ax.set_ylim(0, 48)
    ax.set_xticks([100, 200, 300, 400])
    ax.set_xlabel("acquired assays")
    ax.set_ylabel("runs stopped early without\nthe target (%)")
    ax.legend(title="assays per round", loc="center right", fontsize=S.FS_SMALL + 0.5,
              title_fontsize=S.FS_SMALL + 0.5)
    S.light_grid(ax)
    S.panel_label(ax, "c", dx=-0.2)

    ax = fig.add_subplot(gs[1, 1])
    e4 = pd.read_csv(os.path.join(D, "T5_per_library_08.csv"), index_col=0).iloc[:, 0]
    e1 = pd.read_csv(os.path.join(D, "T5_per_library_09.csv"), index_col=0).iloc[:, 0]
    order = e4.sort_values().index
    y = np.arange(len(order))
    ax.hlines(y, 0, 100 * e4[order], color=S.LIGHT_GREY, lw=1.0)
    ax.scatter(100 * e4[order], y, c=[TYPE_COLOR[typ[l]] for l in order], s=22, zorder=3)
    ax.plot(100 * e1[order], y, "x", color="black", ms=4, zorder=4)
    ax.axvline(0, color="black", lw=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels([lib(l) for l in order], fontsize=7)
    ax.set_xlabel("greedy minus EI (percentage points)")
    n_pos = int((e4 > 0).sum())
    ax.text(0.98, 0.04, f"greedy ahead in {n_pos} of 16", transform=ax.transAxes, ha="right",
            fontsize=S.FS_SMALL + 0.5)
    h = [Line2D([], [], marker="o", ls="", color=S.GREY, label="400 assays"),
         Line2D([], [], marker="x", ls="", color="black", label="100 assays")]
    ax.legend(handles=h, loc="upper left", fontsize=S.FS_SMALL + 0.5)
    S.light_grid(ax, "x")
    S.panel_label(ax, "d", dx=-0.2)
    save(fig, "fig3_budget")


# ------------------------------------------------------------------ Figure 4
def fig4():
    r = rng("fig4")
    e1 = T("E1_plm_gap_per_library.csv")
    e1b = T("E1b_site_gap_per_library.csv")
    g4 = {k: T(f"config_A400/plm_gap_by_{k}.csv") for k in ("n_start", "model")}
    g1 = {k: T(f"config_A100/plm_gap_by_{k}.csv") for k in ("n_start", "model")}
    fig = plt.figure(figsize=(S.W2, 66 * S.MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.15, 1])

    ax = fig.add_subplot(gs[0])
    d = e1[(e1["by"] == "n_start") & (e1["endpoint"] == "prim_at_400")]
    xs = [100, 200, 500, 1000]
    for l, x in d.groupby("dataset"):
        x = x.set_index("level").reindex(xs)
        ax.plot(range(4), 100 * x["gap"].to_numpy(), color=S.LIGHT_GREY, lw=0.8, zorder=1)
    for g, ls, lab, c in ((g4["n_start"], "-", "400 assays", OI["blue"]),
                          (g1["n_start"], "--", "100 assays", OI["vermillion"])):
        g = g.set_index("n_start").loc[xs]
        ax.errorbar(range(4), 100 * g["gap"], yerr=[100 * (g["gap"] - g["lo"]),
                                                    100 * (g["hi"] - g["gap"])],
                    fmt="o" + ls, color=c, lw=1.6, ms=4.5, capsize=2, label=lab, zorder=3)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(range(4))
    ax.set_xticklabels(xs)
    ax.set_xlabel("initial set size")
    ax.set_ylabel("PLM \u2212 cheap encoding (pp)")
    ax.legend(loc="lower left", fontsize=S.FS_SMALL + 0.5)
    S.light_grid(ax)
    S.panel_label(ax, "a", dx=-0.25)

    ax = fig.add_subplot(gs[1])
    g = g4["model"].set_index("model")
    order = list(g["gap"].sort_values().index)
    g1m = g1["model"].set_index("model")
    y = np.arange(len(order))
    for off, gg, c, lab in ((0.17, g, OI["blue"], "400 assays"),
                            (-0.17, g1m, OI["vermillion"], "100 assays")):
        gg = gg.loc[order]
        ax.barh(y + off, 100 * gg["gap"], height=0.32, color=c, label=lab, alpha=0.9)
        ax.errorbar(100 * gg["gap"], y + off, xerr=[100 * (gg["gap"] - gg["lo"]),
                                                    100 * (gg["hi"] - gg["gap"])],
                    fmt="none", ecolor="black", lw=0.8)
    ax.axvline(0, color="black", lw=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels([MODEL_LABEL[m] for m in order])
    ax.set_xlabel("PLM \u2212 cheap encoding (pp)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2,
              fontsize=S.FS_SMALL + 0.5)
    S.light_grid(ax, "x")
    S.panel_label(ax, "b", dx=-0.25)

    ax = fig.add_subplot(gs[2])
    for ep, ls, c, lab in (("prim_at_400", "-", OI["blue"], "400 assays"),
                           ("prim_at_100", "--", OI["vermillion"], "100 assays")):
        d = e1b[e1b["endpoint"] == ep]
        piv = d.pivot(index="dataset", columns="n_start", values="gap")
        piv = piv[xs]
        mu, lo, hi = [], [], []
        for n in xs:
            v = piv[n].dropna().to_numpy()
            bs = [r.choice(v, len(v)).mean() for _ in range(2000)]
            mu.append(v.mean())
            lo.append(np.percentile(bs, 2.5))
            hi.append(np.percentile(bs, 97.5))
        mu, lo, hi = map(np.array, (mu, lo, hi))
        if ep == "prim_at_400":
            for l in piv.index:
                ax.plot(range(4), 100 * piv.loc[l].values, color=S.LIGHT_GREY, lw=0.8, zorder=1)
        ax.errorbar(range(4), 100 * mu, yerr=[100 * (mu - lo), 100 * (hi - mu)], fmt="o" + ls,
                    color=c, lw=1.6, ms=4.5, capsize=2, label=lab, zorder=3)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(range(4))
    ax.set_xticklabels(xs)
    ax.set_xlabel("initial set size")
    ax.set_ylabel("site/delta \u2212 mean-pooled (pp)")
    ax.legend(loc="upper left", fontsize=S.FS_SMALL + 0.5)
    S.light_grid(ax)
    S.panel_label(ax, "c", dx=-0.25)
    save(fig, "fig4_plm")


# ------------------------------------------------------------------ Figure 5
def fig5():
    fig = plt.figure(figsize=(S.W2, 84 * S.MM))
    # a short second row holds the legend: a figure legend floated under the axes lands on
    # the x-axis labels, because constrained layout does not reserve space for one
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.09])
    keyed = {("saprot_650m", "ridge"): "SaProt + ridge", ("prost_t5", "rf"): "ProstT5 + RF",
             ("one_hot", "svr"): "one-hot + SVR", ("ankh_base", "ridge"): "Ankh + ridge"}
    slots = {"100": [(0.46, 0.93), (0.46, 0.855), (0.46, 0.78), (0.46, 0.705)],
             "400": [(0.34, 0.30), (0.34, 0.225), (0.34, 0.15), (0.34, 0.075)]}
    for k, (A, letter) in enumerate((("100", "a"), ("400", "b"))):
        ax = fig.add_subplot(gs[0, k])
        c = T(f"config_A{A}/combinations.csv")
        c = c[c["cpu_h"] > 0]
        fam = c["embedding"].map(S.EMB_FAMILY)
        for f in S.FAMILY_ORDER:
            m = fam == f
            ax.scatter(c.loc[m, "cpu_h"], 100 * c.loc[m, "success"], s=14,
                       marker=S.FAMILY_MARKER[f], color=S.FAMILY_COLOR[f], alpha=0.8,
                       lw=0, zorder=2, label=f)
        tie = c["tied_with_best"]
        ax.scatter(c.loc[tie, "cpu_h"], 100 * c.loc[tie, "success"], s=44, facecolors="none",
                   edgecolors="black", lw=0.7, zorder=3)
        cs = c.sort_values("cpu_h")
        front, best = [], -1
        for _, r in cs.iterrows():
            if r["success"] > best:
                best = r["success"]
                front.append((r["cpu_h"], 100 * r["success"]))
        fx, fy = zip(*front)
        ax.step(fx, fy, where="post", color="black", lw=0.9, ls="--", zorder=1)
        for n, ((e, m), lab) in enumerate(keyed.items(), 1):
            r = c[(c["embedding"] == e) & (c["model"] == m)]
            if len(r):
                r = r.iloc[0]
                ax.annotate(str(n), (r["cpu_h"], 100 * r["success"]), xytext=(5, 4),
                            textcoords="offset points", fontsize=8, fontweight="bold",
                            color="black", zorder=6)
        ax.set_xscale("log")
        ax.set_xlabel("CPU-hours per run (model fitting)")
        if k == 0:
            ax.set_ylabel("success within budget (%)")
        S.light_grid(ax)
        S.panel_label(ax, letter, dx=-0.16)
        if k == 0:
            hh = [Line2D([], [], marker=S.FAMILY_MARKER[f], ls="", color=S.FAMILY_COLOR[f],
                         label=f, ms=4.5) for f in S.FAMILY_ORDER]
            hh.append(Line2D([], [], marker="o", ls="", mfc="none", mec="black", ms=7,
                             label="tied with best"))
    lax = fig.add_subplot(gs[1, :])
    lax.axis("off")
    lax.legend(handles=hh, loc="center", ncol=6, fontsize=S.FS_SMALL + 0.5,
               columnspacing=1.2, handletextpad=0.4, frameon=False)
    save(fig, "fig5_default")


# ------------------------------------------------------------------ Figure 6
def fig6():
    # the ESM-C-inclusive variant: the exclusion is pre-registered for every comparison of
    # combinations, and the caption states why its number is not comparable
    rec = T("E4_recommendations_with_esmc.csv")
    bb = T("E5_best_batch_by_budget.csv")
    lab_e = {**S.EMB_LABEL}
    lab_m = S.MODEL_LABEL
    fig = plt.figure(figsize=(S.W2, 92 * S.MM))
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    cols = {"prim_at_100": 0.215, "prim_at_400": 0.62}
    for ep, x0 in cols.items():
        ax.text(x0 + 0.19, 0.915, "100 acquired assays" if ep.endswith("100") else "400 acquired assays",
                ha="center", fontsize=S.FS_LABEL)
        ax.text(x0 + 0.095, 0.882, "best overall", ha="center", fontsize=S.FS_SMALL + 0.5, color="#444")
        ax.text(x0 + 0.285, 0.882, "best cheap (≤0.05 CPU-h)", ha="center",
                fontsize=S.FS_SMALL + 0.5, color="#444")
    cmap = plt.get_cmap(S.SEQ_CMAP)
    for i, ns in enumerate((100, 200, 500, 1000)):
        yy = 0.80 - i * 0.145
        ax.text(0.02, yy, f"initial set\n{ns}", fontsize=S.FS_LABEL, va="center", fontweight="bold")
        for ep, x0 in cols.items():
            for j, pool in enumerate(("overall", "cheap")):
                r = rec[(rec["endpoint"] == ep) & (rec["n_start"] == ns) & (rec["pool"] == pool)
                        & (rec["rank"] == 1)]
                xx = x0 + j * 0.19
                if not len(r):
                    continue
                r = r.iloc[0]
                v = r["success"]
                ax.add_patch(Rectangle((xx, yy - 0.062), 0.187, 0.124, color=cmap(0.15 + 0.8 * v),
                                       lw=0, alpha=0.9))
                tc = "white" if v > 0.55 else "#111"
                e = lab_e.get(r["embedding"], r["embedding"])
                ax.text(xx + 0.094, yy + 0.022, f"{e}", ha="center", va="center", fontsize=7.2,
                        color=tc, fontweight="bold")
                ax.text(xx + 0.094, yy - 0.012, f"+ {lab_m[r['model']]}", ha="center", va="center",
                        fontsize=7.2, color=tc, fontweight="bold")
                ax.text(xx + 0.094, yy - 0.045, f"{100 * v:.0f}%", ha="center", va="center",
                        fontsize=6.8, color=tc)
    ax.plot([0.02, 0.98], [0.195, 0.195], color="#999", lw=0.6)
    ax.text(0.02, 0.145, "assays per\nround", fontsize=S.FS_LABEL, va="center", fontweight="bold")
    for ep, x0 in cols.items():
        A = int(ep.split("_")[-1])
        r = bb[bb["budget"] == A].iloc[0]
        ax.text(x0 + 0.19, 0.145, f"{int(r['best'])}", ha="center", va="center", fontsize=14,
                fontweight="bold", color=OI["vermillion"])
        vals = {int(k.split('_')[1]): r[k] for k in r.index if k.startswith("batch_") and pd.notna(r[k])}
        ax.text(x0 + 0.19, 0.075, "  ".join(f"{k}: {100 * v:.0f}%" for k, v in sorted(vals.items())),
                ha="center", va="center", fontsize=6.6, color="#333")
    save(fig, "fig6_guide")


# ------------------------------------------------------------------ SI figures
def figS1():
    m = T("E2_combo_by_library_prim_at_100.csv", index_col=0)
    size = T("T0_libraries.csv", index_col=0)["n_variants"]
    m = m[sorted(m.columns, key=lambda l: size[l])]
    m["_"] = m.mean(axis=1)
    m = m.sort_values("_", ascending=False).drop(columns="_")
    top = m.head(40)
    fig = plt.figure(figsize=(S.W2, 150 * S.MM))
    ax = fig.add_subplot(111)
    im = ax.imshow(100 * top.to_numpy(), aspect="auto", cmap=S.SEQ_CMAP, vmin=0, vmax=100)
    ax.set_xticks(range(top.shape[1]))
    ax.set_xticklabels([lib(l) for l in top.columns], rotation=45, ha="right")
    def lab(c):
        e, mo = c.split("+")
        return f"{S.EMB_LABEL.get(e, e)} + {S.MODEL_LABEL[mo]}"
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([lab(c) for c in top.index], fontsize=6.8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label("success within 100 assays (%)", fontsize=S.FS_SMALL + 0.5)
    save(fig, "figS1_combo_by_library", si=True)


def figS2():
    cv = T("T5_budget_curves.csv")
    typ = T("T0_libraries.csv", index_col=0)["type"]
    size = T("T0_libraries.csv", index_col=0)["n_variants"]
    libs = sorted(size.index, key=lambda l: size[l])
    bcol = {10: OI["blue"], 20: OI["green"], 50: OI["orange"], 100: OI["vermillion"]}
    fig, axs = plt.subplots(4, 4, figsize=(S.W2, 150 * S.MM), sharex=True, sharey=True)
    for ax, l in zip(axs.ravel(), libs):
        d = cv[cv["dataset"] == l]
        for ng, x in d.groupby("n_gain"):
            x = x[x["budget"] <= 800]
            ax.plot(x["budget"], 100 * x["success"], "-", lw=1.1, color=bcol[ng])
        ax.set_title(f"{lib(l)}", fontsize=S.FS_LABEL, loc="left", color=TYPE_COLOR[typ[l]])
        S.light_grid(ax)
        ax.set_xlim(0, 800)
        ax.set_ylim(0, 100)
    for ax in axs[-1]:
        ax.set_xlabel("acquired assays")
    for ax in axs[:, 0]:
        ax.set_ylabel("success (%)")
    h = [Line2D([], [], color=bcol[k], lw=1.5, label=f"{k} per round") for k in bcol]
    axs[0, 0].legend(handles=h, fontsize=6.4, loc="lower right")
    save(fig, "figS2_budget_by_library", si=True)


def figS3():
    e = T("E3_start_contamination.csv")
    size = T("T0_libraries.csv", index_col=0)["n_variants"]
    p = e.pivot(index="dataset", columns="n_start", values="prim_at_start")
    p = p.loc[sorted(p.index, key=lambda l: size[l])]
    fig = plt.figure(figsize=(S.W15, 90 * S.MM))
    ax = fig.add_subplot(111)
    im = ax.imshow(100 * p.to_numpy(), aspect="auto", cmap="rocket_r", vmin=0, vmax=70)
    ax.set_xticks(range(4))
    ax.set_xticklabels(p.columns)
    ax.set_yticks(range(len(p)))
    ax.set_yticklabels([lib(l) for l in p.index])
    for i in range(p.shape[0]):
        for j in range(p.shape[1]):
            v = 100 * p.iloc[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if v > 35 else "#222")
    ax.set_xlabel("initial set size")
    cb = fig.colorbar(im, ax=ax, fraction=0.05)
    cb.set_label("runs whose starting set already holds a target (%)", fontsize=S.FS_SMALL + 0.5)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    save(fig, "figS3_start_contamination", si=True)


def figS4():
    H = T("T2_heterogeneity_cr2.csv")
    fig = plt.figure(figsize=(S.W2, 70 * S.MM))
    ax = fig.add_subplot(111)
    specs = [(ep, lg, gd) for ep in ("prim_at_400", "prim_at_100") for lg in (False, True)
             for gd in (False, True)]
    fl = {False: "identity", True: "logit"}
    for j, f in enumerate(FACT_ORDER):
        for k, (ep, lg, gd) in enumerate(specs):
            r = H[(H["factor"] == f) & (H["endpoint"] == ep) & (H["logit"] == lg)
                  & (H["guided_only"] == gd)].iloc[0]
            x = j + (k - 3.5) * 0.095
            c = OI["blue"] if ep.endswith("400") else OI["vermillion"]
            ax.plot([x, x], [100 * r["i2_lo"], 100 * r["i2_hi"]], color=c, lw=1.2)
            ax.plot(x, 100 * r["i2_cr2"], marker="o" if not gd else "s", ms=3.8,
                    mfc=c if not lg else "white", mec=c, ls="")
    ax.axhline(50, color="black", lw=0.7, ls="--")
    ax.text(4.55, 51.5, "moderate", fontsize=S.FS_SMALL + 0.5, ha="right")
    ax.set_xticks(range(5))
    ax.set_xticklabels([FACT_LABEL[f] for f in FACT_ORDER])
    ax.set_ylabel("I² across 16 libraries (%), CR2")
    ax.set_ylim(0, 100)
    h = [Line2D([], [], marker="o", ls="", color=OI["blue"], label="400 assays"),
         Line2D([], [], marker="o", ls="", color=OI["vermillion"], label="100 assays"),
         Line2D([], [], marker="o", ls="", mfc="none", mec="black", label="identity link"),
         Line2D([], [], marker="o", ls="", color="black", label="logit"),
         Line2D([], [], marker="s", ls="", color="black", label="guided arms only")]
    ax.legend(handles=h, ncol=5, loc="lower center", fontsize=S.FS_SMALL + 0.5,
              columnspacing=0.8)
    S.light_grid(ax)
    save(fig, "figS4_heterogeneity", si=True)


def figS6():
    cx = T("T5_crossover.csv").set_index("dataset")
    typ = T("T0_libraries.csv", index_col=0)["type"]
    fig = plt.figure(figsize=(S.W1 * 1.25, 80 * S.MM))
    ax = fig.add_subplot(111)
    c = cx.drop(index="POOLED").sort_values("crossover_assays")
    y = np.arange(len(c))
    ax.hlines(y, 0, c["crossover_assays"], color=S.LIGHT_GREY, lw=1.0)
    ax.scatter(c["crossover_assays"], y, c=[TYPE_COLOR[typ[l]] for l in c.index], s=22, zorder=3)
    ax.axvline(cx.loc["POOLED", "crossover_assays"], color="black", ls="--", lw=1.0)
    ax.text(cx.loc["POOLED", "crossover_assays"] + 4, 0.2,
            f"pooled {cx.loc['POOLED', 'crossover_assays']:.0f}", fontsize=S.FS_SMALL + 0.5)
    ax.set_yticks(y)
    ax.set_yticklabels([lib(l) for l in c.index], fontsize=7)
    ax.set_xlabel("budget where batch 10 stops leading batch 100 (assays)")
    ax.set_xlim(0, 310)
    S.light_grid(ax, "x")
    type_dot_legend(ax, "lower right")
    save(fig, "figS6_crossover", si=True)


def figS5():
    fs = T("T1_factor_sd_by_library.csv")
    fs = fs[fs["endpoint"] == "prim_at_400"]
    size = T("T0_libraries.csv", index_col=0)["n_variants"]
    typ = T("T0_libraries.csv", index_col=0)["type"]
    libs = sorted(size.index, key=lambda l: size[l])
    cols = [OI["blue"], OI["green"], OI["vermillion"], OI["orange"], OI["purple"]]
    fig, axs = plt.subplots(4, 4, figsize=(S.W2, 140 * S.MM), sharey=True)
    for ax, l in zip(axs.ravel(), libs):
        d = fs[fs["dataset"] == l].set_index("factor").loc[FACT_ORDER]
        ax.bar(range(5), d["sd"], color=cols, yerr=[d["sd"] - d["lo"], d["hi"] - d["sd"]],
               error_kw=dict(lw=0.7, ecolor="black"), width=0.75)
        ax.set_title(lib(l), fontsize=S.FS_LABEL, loc="left", color=TYPE_COLOR[typ[l]])
        ax.set_xticks([])
        S.light_grid(ax)
    for ax in axs[:, 0]:
        ax.set_ylabel("between-level SD")
    h = [Rectangle((0, 0), 1, 1, color=c) for c in cols]
    fig.legend(h, [FACT_LABEL[f] for f in FACT_ORDER], ncol=5, loc="lower center",
               fontsize=S.FS_SMALL + 0.5, bbox_to_anchor=(0.5, -0.03))
    save(fig, "figS5_factor_sd", si=True)


# ------------------------------------------------------------------ Figure: guidance premium
def fig_guidance():
    """What machine-learning guidance buys over screening the same number of variants."""
    cv = T("P1_guidance_curves.csv")
    by = T("P1_guidance_by_library.csv", index_col=0)
    typ = T("T0_libraries.csv", index_col=0)["type"]
    info = __import__("json").load(open(os.path.join(D, "positive_info.json")))
    fig = plt.figure(figsize=(S.W2, 66 * S.MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 1.0])

    ax = fig.add_subplot(gs[0])
    m = cv["budget"] <= 1000
    for col, c, lab, ls in (("greedy", OI["blue"], "greedy", "-"),
                            ("ei", OI["green"], "expected improvement", "-"),
                            ("random", S.GREY, "random", "-")):
        ax.plot(cv.loc[m, "budget"], 100 * cv.loc[m, col], ls, color=c, lw=1.6 if ls == "-" else 1.1,
                label=lab)
    ax.set_xlabel("acquired assays")
    ax.set_ylabel("campaigns reaching a target (%)")
    ax.set_xlim(0, 1000)
    ax.set_ylim(0, 118)        # headroom so the legend clears the guided curves
    ax.legend(loc="upper left", fontsize=S.FS_SMALL + 0.5, framealpha=0.9)
    S.light_grid(ax)
    S.panel_label(ax, "a", dx=-0.2)

    ax = fig.add_subplot(gs[1])
    xs = [100, 200, 400]
    vals = [100 * info[f"greedy_at_{A}"] for A in xs]
    rnd = [100 * info[f"random_at_{A}"] for A in xs]
    x = np.arange(3)
    ax.bar(x - 0.2, vals, width=0.38, color=OI["blue"], label="greedy")
    ax.bar(x + 0.2, rnd, width=0.38, color=S.GREY, label="random")
    for i, A in enumerate(xs):
        ax.text(i, max(vals[i], rnd[i]) + 2.5, f"{info[f'fold_at_{A}']:.1f}$\\times$",
                ha="center", fontsize=S.FS_SMALL + 1, fontweight="bold", color=OI["vermillion"])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{A}" for A in xs])
    ax.set_xlabel("assay budget")
    ax.set_ylabel("campaigns reaching a target (%)")
    ax.set_ylim(0, 92)
    ax.legend(loc="upper left", fontsize=S.FS_SMALL + 0.5)
    S.light_grid(ax)
    S.panel_label(ax, "b", dx=-0.24)

    ax = fig.add_subplot(gs[2])
    b = by.sort_values("fold")
    y = np.arange(len(b))
    ax.hlines(y, 1, b["fold"], color=S.LIGHT_GREY, lw=1.0)
    ax.scatter(b["fold"], y, c=[TYPE_COLOR[typ[l]] for l in b.index], s=22, zorder=3)
    ax.axvline(1, color="black", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([lib(l) for l in b.index], fontsize=7)
    ax.set_xlabel("greedy / random,\n400 acquired assays")
    ax.set_xlim(0, 5.4)
    ax.text(0.97, 0.04, f"guidance wins\non {int((by['fold'] > 1).sum())} of {len(by)}",
            transform=ax.transAxes, ha="right", fontsize=S.FS_SMALL + 0.5)
    S.light_grid(ax, "x")
    S.panel_label(ax, "c", dx=-0.3)
    save(fig, "fig2_guidance")


# ------------------------------------------------------------------ Figure: how to select
def fig_selection():
    """Transfer depends on the selection rule, not only on the benchmark."""
    r = rng("fig_selection")
    st = T("P2_selection_strategies.csv")
    pk = T("P2_selection_picks.csv")
    rec = T("P3_recovery.csv").set_index("budget")
    order = ["highest mean success", "best worst case", "best mean rank",
             "most often in top decile"]
    short = {"highest mean success": "mean\nsuccess", "best worst case": "worst\ncase",
             "best mean rank": "mean\nrank", "most often in top decile": "top\ndecile"}
    fig = plt.figure(figsize=(S.W2, 70 * S.MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.45, 0.85, 1.0])

    ax = fig.add_subplot(gs[0])
    n = int(st["n_combos"].iloc[0])
    for k, (bud, c) in enumerate(((100, OI["vermillion"]), (400, OI["blue"]))):
        for i, s in enumerate(order):
            d = pk[(pk.budget == bud) & (pk.strategy == s)]["rank"]
            xx = i + (k - 0.5) * 0.34
            ax.scatter(np.full(len(d), xx) + r.normal(0, 0.045, len(d)), d, s=9,
                       color=c, alpha=0.55, lw=0)
            ax.plot([xx - 0.13, xx + 0.13], [d.median()] * 2, color=c, lw=2.2,
                    solid_capstyle="butt")
    ax.axhspan(0, n * 0.1, color=OI["green"], alpha=0.12, lw=0)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([short[s] for s in order], fontsize=7, linespacing=1.0)
    ax.set_xlim(-0.5, len(order) - 0.5)
    ax.set_ylabel(f"rank on the held-out landscape\n(of {n}; lower is better)")
    ax.invert_yaxis()
    # the band is named in the legend: any in-axes label sits on one column's points
    h = [Line2D([], [], marker="o", ls="", color=OI["vermillion"], label="100 assays"),
         Line2D([], [], marker="o", ls="", color=OI["blue"], label="400 assays"),
         Rectangle((0, 0), 1, 1, color=OI["green"], alpha=0.25,
                   label=f"top decile (of {n})")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3,
              fontsize=S.FS_SMALL + 0.5, columnspacing=1.0, handletextpad=0.4)
    S.light_grid(ax)
    S.panel_label(ax, "a", dx=-0.22)

    ax = fig.add_subplot(gs[1])
    for k, (bud, c) in enumerate(((100, OI["vermillion"]), (400, OI["blue"]))):
        v = [100 * st[(st.budget == bud) & (st.strategy == s)]["recovery"].iloc[0] for s in order]
        ax.barh(np.arange(len(order)) + (0.5 - k) * 0.36, v, height=0.33, color=c,
                label=f"{bud} assays")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([])        # same four rules, same order, as panel (a)
    ax.invert_yaxis()
    ax.set_xlabel("gain recovered (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2,
              fontsize=S.FS_SMALL + 0.5)
    S.light_grid(ax, "x")
    S.panel_label(ax, "b", dx=-0.30)

    ax = fig.add_subplot(gs[2])
    w = 0.6
    ticks = []
    for k, bud in enumerate((100, 400)):
        r = rec.loc[bud]
        best = st[(st.budget == bud) & (st.strategy == "most often in top decile")].iloc[0]
        lead = st[(st.budget == bud) & (st.strategy == "highest mean success")].iloc[0]
        xs = k * 3 + np.arange(4) * 0.62
        vals = [100 * r["oracle"], 100 * best["mean_success"], 100 * lead["mean_success"],
                100 * r["median_combo"]]
        cols = ["#444444", OI["green"], OI["orange"], S.LIGHT_GREY]
        ax.bar(xs, vals, width=w * 0.85, color=cols)
        for x, v in zip(xs, vals):
            ax.text(x, v + 1.5, f"{v:.0f}", ha="center", fontsize=6.4)
        ticks.append((xs.mean(), f"{bud} assays"))
    ax.set_xticks([t[0] for t in ticks])
    ax.set_xticklabels([t[1] for t in ticks])
    ax.set_ylim(0, 112)       # headroom for the value labels above the tallest bars
    ax.set_ylabel("campaigns reaching a target (%)")
    h = [Rectangle((0, 0), 1, 1, color=c) for c in ("#444444", OI["green"], OI["orange"], S.LIGHT_GREY)]
    ax.legend(h, ["landscape best", "top-decile rule", "leaderboard", "median combination"],
              fontsize=6.2, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.12),
              columnspacing=0.8, handlelength=1.0)
    S.light_grid(ax)
    S.panel_label(ax, "c", dx=-0.26)
    save(fig, "fig3_selection")



# ------------------------------------------------------------------ Figure: zero-shot
def fig_zeroshot():
    """Guidance against a label-free ranking, charged in total assays."""
    R1 = T("R1_total_assay_comparison.csv")
    typ = T("T0_libraries.csv", index_col=0)["type"]
    fig = plt.figure(figsize=(S.W2, 62 * S.MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.05])

    ax = fig.add_subplot(gs[0])
    for A, c, mk in ((100, OI["blue"], "o"), (400, OI["green"], "s")):
        d = R1[R1["acquired"] == A].sort_values("n_start")
        ax.plot(d["n_start"], d["fold"], mk + "-", color=c, ms=4.5, lw=1.5,
                label=f"{A} acquired")
    ax.axhline(1, color="black", lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_xticks([100, 200, 500, 1000])
    ax.set_xticklabels(["100", "200", "500", "1000"])
    ax.minorticks_off()
    ax.set_xlabel("initial set size")
    ax.set_ylabel("guided / random screening\n(equal total assays)")
    ax.set_ylim(0.9, 2.5)
    ax.legend(fontsize=S.FS_SMALL + 0.5, loc="upper right")
    S.light_grid(ax)
    S.panel_label(ax, "a", dx=-0.24)

    ax = fig.add_subplot(gs[1])
    buds = [200, 500, 600]
    x = np.arange(len(buds))
    gv, zv, rv = [], [], []
    for Tb in buds:
        d = T(f"R2_zeroshot_T{Tb}.csv", index_col=0)
        gv.append(100 * d["guided"].mean())
        zv.append(100 * d["zeroshot"].mean())
        r1 = R1[R1["total"] == Tb]
        rv.append(100 * r1["screen"].iloc[0] if len(r1) else np.nan)
    ax.bar(x - 0.26, gv, 0.25, color=OI["blue"], label="guided")
    ax.bar(x, zv, 0.25, color=OI["purple"], label="zero-shot")
    ax.bar(x + 0.26, rv, 0.25, color=S.GREY, label="random")
    ax.set_xticks(x)
    ax.set_xticklabels([str(b) for b in buds])
    ax.set_xlabel("total assays")
    ax.set_ylabel("campaigns reaching a target (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=S.FS_SMALL + 0.5, ncol=1, loc="upper left")
    S.light_grid(ax)
    S.panel_label(ax, "b", dx=-0.26)

    ax = fig.add_subplot(gs[2])
    d = T("R2_zeroshot_T500.csv", index_col=0)
    d["diff"] = 100 * (d["guided"] - d["zeroshot"])
    d = d.sort_values("diff")
    y = np.arange(len(d))
    ax.barh(y, d["diff"], color=[TYPE_COLOR[typ[l]] for l in d.index], height=0.7)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([lib(l) for l in d.index], fontsize=6.4)
    ax.set_xlabel("guided \u2212 zero-shot (pp)\n500 total assays")
    S.light_grid(ax, "x")
    S.panel_label(ax, "c", dx=-0.34)
    save(fig, "fig4_zeroshot")


# ------------------------------------------------------------------ Figure: family x model
def fig_family():
    """Which representation family needs which regressor."""
    fig, axs = plt.subplots(1, 2, figsize=(S.W2, 64 * S.MM))
    for ax, (A, ttl) in zip(axs, ((100, "100 assays"), (400, "400 assays"))):
        m = T(f"config_A{A}/family_x_regressor.csv", index_col=0)
        m = m.drop(index=[i for i in m.index if i == "col_mean"], errors="ignore")
        m = m.drop(columns=[c for c in m.columns if c == "row_mean"], errors="ignore")
        m = m.loc[m.mean(axis=1).sort_values(ascending=False).index]
        m = m[m.mean(axis=0).sort_values(ascending=False).index]
        im = ax.imshow(100 * m.to_numpy(), aspect="auto", cmap=S.SEQ_CMAP, vmin=20, vmax=95)
        ax.set_xticks(range(m.shape[1]))
        ax.set_xticklabels([MODEL_LABEL.get(c, c) for c in m.columns], rotation=40, ha="right")
        ax.set_yticks(range(m.shape[0]))
        ax.set_yticklabels([i.replace(" (variant - WT)", "") for i in m.index], fontsize=6.6)
        if ax is axs[1]:
            ax.set_yticklabels([])
        for a_ in range(m.shape[0]):
            for b_ in range(m.shape[1]):
                v = 100 * m.iloc[a_, b_]
                ax.text(b_, a_, f"{v:.0f}", ha="center", va="center", fontsize=5.8,
                        color="white" if v > 62 else "#222")
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02)
    cb.set_label("campaigns reaching a target (%)", fontsize=S.FS_SMALL + 0.5)
    cb.ax.tick_params(labelsize=S.FS_SMALL)
    S.panel_label(axs[0], "a", dx=-0.42)
    S.panel_label(axs[1], "b", dx=-0.06)
    save(fig, "fig7_family")


if __name__ == "__main__":
    which = sys.argv[1:] or ["fig1", "fig_guidance", "fig_selection", "fig2", "fig3",
                             "fig4", "fig5", "fig6",
                             "fig_zeroshot", "fig_family",
                             "figS1", "figS2", "figS3", "figS4", "figS5", "figS6"]
    for w in which:
        globals()[w]()
