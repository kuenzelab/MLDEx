#!/usr/bin/env python3
# MLDEx - ESMC layer-selection sweep: parse the raw logs and score which layer to embed with
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""ESMC layer-selection sweep: parse the raw logs and score which layer to embed with.

The sweep is a cross-validated surrogate-quality comparison, not a campaign: for every
(library, ESMC size, regressor, training-set size) cell it refits the regressor on the
embedding taken from each transformer layer in turn, three trials per layer, and records
Spearman, Pearson, NDCG@k, R^2 and MSE on held-out variants.

That makes it a different measurement from campaign success, so it is scored on its own
terms here. The question it answers is the practical one: the final hidden layer is the
default choice, and the sweep says what that default costs.

Inputs   ESMC_layer_comparison/<LIB>_<esmc_300m|esmc_600m>_<regressor>_<n_start>/
             esmc_comparison_results.txt
Outputs  results/tables/esmc_layer_*.csv
         manuscript/paper/figures/FigE2_esmc_layers.pdf

Notes:
    - the legacy sweep uses a feed-forward net, which is not in the current panel
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

S.apply_style()
T = S.TABLES
SWEEP = S.ROOT / "ESMC_layer_comparison"

LINE = re.compile(
    r"^\s*(\d+)\.\s*Layer\s+(\d+)\.\s*trial.*?\(\s*([-\d.]+),\s*([-\d.]+),"
    r"\s*([-\d.]+),\s*([-\d.]+),\s*([-\d.]+)\s*\)")
DIRNAME = re.compile(r"^([A-Z0-9]+)_(esmc_\d+m)_([a-z_]+)_(\d+)$")
MODEL_ORDER = ["linear", "ridge", "elastic_net", "svr", "rf", "lightgbm", "fnn"]
FAMILY = {**S.MODEL_FAMILY, "fnn": "neural network"}
SIZE_LABEL = {"esmc_300m": "ESMC 300M", "esmc_600m": "ESMC 600M"}


def save(df, name):
    df.to_csv(T / name, index=False)
    print(f"  wrote results/tables/{name:<42} {len(df):>6,} rows")
    return df


def parse() -> pd.DataFrame:
    rows, skipped = [], 0
    for d in sorted(SWEEP.iterdir()):
        if not d.is_dir():
            continue
        m = DIRNAME.match(d.name)
        f = d / "esmc_comparison_results.txt"
        if not m or not f.exists():
            skipped += 1
            continue
        lib, size, model, nstart = m.groups()
        for line in f.read_text().splitlines():
            g = LINE.match(line)
            if not g:
                continue
            layer, trial, spea, pear, ndcg, r2, mse = g.groups()
            rows.append({"dataset": lib, "esmc": size, "model": model,
                         "n_start": int(nstart), "layer": int(layer),
                         "trial": int(trial), "spearman": float(spea),
                         "pearson": float(pear), "ndcg": float(ndcg),
                         "r2": float(r2), "mse": float(mse)})
    d = pd.DataFrame(rows)
    print(f"  parsed {len(d):,} rows from {d.groupby(['dataset','esmc','model','n_start']).ngroups} "
          f"cells ({skipped} non-result entries skipped)")
    return d


def tables(d: pd.DataFrame) -> dict:
    """tables.
    
    Notes:
        - The naive gain above takes the maximum over ~30 layers of a quantity measured
          with
        - 3 trials, so it is the maximum of a noisy sample and is upward-biased by
        - mean depth profile is nearly flat, which is what that bias looks like.
        - Fix: select the layer on two trials and score it on the held-out third. That
          is an
        - unbiased estimate of what the selection procedure actually buys.
    """
    print("=" * 78)
    print("ESMC LAYER SWEEP")
    print("=" * 78)
    save(d, "esmc_layer_raw.csv")

    cell = (d.groupby(["dataset", "esmc", "model", "n_start", "layer"], observed=True)
              [["spearman", "pearson", "ndcg", "r2", "mse"]].mean().reset_index())
    save(cell, "esmc_layer_by_cell.csv")

    prof = (cell.groupby(["esmc", "model", "layer"], observed=True)["spearman"]
                .agg(["mean", "std", "size"]).reset_index()
                .rename(columns={"mean": "spearman_mean", "std": "spearman_sd",
                                 "size": "n_cells"}))
    save(prof, "esmc_layer_profile_by_model.csv")

    rows = []
    for (ds, sz, mdl, ns), g in cell.groupby(["dataset", "esmc", "model", "n_start"],
                                             observed=True):
        g = g.sort_values("layer")
        last = g.iloc[-1]
        best = g.loc[g["spearman"].idxmax()]
        rows.append({"dataset": ds, "esmc": sz, "model": mdl, "n_start": ns,
                     "n_layers": int(g["layer"].max() + 1),
                     "layer_last": int(last["layer"]), "spearman_last": last["spearman"],
                     "layer_best": int(best["layer"]), "spearman_best": best["spearman"],
                     "gain": best["spearman"] - last["spearman"],
                     "best_frac_depth": best["layer"] / g["layer"].max()})
    cost = save(pd.DataFrame(rows), "esmc_layer_last_vs_best.csv")

    sel = []
    for (ds, sz, mdl, ns), g in d.groupby(["dataset", "esmc", "model", "n_start"],
                                          observed=True):
        piv = g.pivot_table(index="layer", columns="trial", values="spearman")
        if not {1, 2, 3}.issubset(piv.columns) or piv.isna().any().any():
            continue
        fit = piv[[1, 2]].mean(axis=1)
        held = piv[3]
        pick = int(fit.idxmax())
        last = int(piv.index.max())
        sel.append({"dataset": ds, "esmc": sz, "model": mdl, "n_start": ns,
                    "layer_picked": pick, "layer_last": last,
                    "held_picked": float(held.loc[pick]),
                    "held_last": float(held.loc[last]),
                    "gain_heldout": float(held.loc[pick] - held.loc[last]),
                    "gain_insample": float(fit.max() - fit.loc[last])})
    sl = save(pd.DataFrame(sel), "esmc_layer_selection_heldout.csv")
    g_naive = float(sl["gain_insample"].median())
    g_true = float(sl["gain_heldout"].median())
    lo, hi = sl["gain_heldout"].quantile([0.25, 0.75])
    frac = float((sl["gain_heldout"] > 0).mean())
    print(f"\n  SELECTION BIAS CHECK ({len(sl)} cells, layer chosen on 2 trials, "
          f"scored on the 3rd)")
    print(f"    in-sample gain (biased):  {g_naive:+.3f}")
    print(f"    held-out gain (honest):   {g_true:+.3f} "
          f"(IQR {lo:+.3f} to {hi:+.3f})")
    print(f"    bias:                     {g_naive - g_true:+.3f}")
    print(f"    cells where selection still helps out of sample: {100 * frac:.0f} %")

    med = float(cost["gain"].median())
    q1, q3 = cost["gain"].quantile([0.25, 0.75])
    frac_pos = float((cost["gain"] > 0).mean())
    depth = float(cost["best_frac_depth"].median())
    print(f"\n  cells: {len(cost)}")
    print(f"  best layer beats the final layer in {100 * frac_pos:.0f} % of cells")
    print(f"  median Spearman gained by choosing the layer: {med:+.3f} "
          f"(IQR {q1:+.3f} to {q3:+.3f})")
    print(f"  median depth of the best layer: {100 * depth:.0f} % through the stack")

    by_size = cost.groupby("esmc")["gain"].median()
    print("\n  median gain by model size:")
    for k, v in by_size.items():
        print(f"    {SIZE_LABEL[k]:<12} {v:+.3f}")

    best_layer_mode = (cost.groupby("esmc")["layer_best"]
                           .agg(lambda s: s.value_counts().idxmax()))
    print("\n  most frequently selected layer:")
    for k, v in best_layer_mode.items():
        n_lay = int(cost[cost["esmc"] == k]["n_layers"].iloc[0])
        print(f"    {SIZE_LABEL[k]:<12} layer {int(v)} of {n_lay - 1}")

    return {"esmc_layer_gain_heldout": g_true,
            "esmc_layer_gain_insample": g_naive,
            "esmc_layer_gain_heldout_q1": float(lo),
            "esmc_layer_gain_heldout_q3": float(hi),
            "esmc_layer_selection_bias": g_naive - g_true,
            "esmc_layer_frac_improved_heldout": frac,
            "esmc_layer_n_cells": int(len(cost)),
            "esmc_layer_gain_median": med,
            "esmc_layer_gain_q1": float(q1), "esmc_layer_gain_q3": float(q3),
            "esmc_layer_frac_improved": frac_pos,
            "esmc_layer_best_depth_frac": depth,
            "esmc_layer_gain_300m": float(by_size.get("esmc_300m", np.nan)),
            "esmc_layer_gain_600m": float(by_size.get("esmc_600m", np.nan)),
            "esmc_layer_n_layers_600m": int(
                cost[cost["esmc"] == "esmc_600m"]["n_layers"].iloc[0]),
            "esmc_layer_n_layers_300m": int(
                cost[cost["esmc"] == "esmc_300m"]["n_layers"].iloc[0])}


def figure(d: pd.DataFrame) -> None:
    """Three panels, one message each, no line spaghetti.

    a  where in the stack the signal is, as a heat map: twelve overlapping lines are
       unreadable at print size and a matrix says the same thing in one glance
    b  where the selected layer actually falls
    c  what selecting it is worth, honest estimate against the biased one
    
    Notes:
        - where an unguarded call raises AttributeError and this figure cannot be
          rebuilt.
        - heat maps share a colour scale; the second sits flush against the first
        - --- c: the gain, biased against honest
          ---------------------------------------------
    """
    print("\n" + "=" * 78)
    print("FIGURE")
    print("=" * 78)
    import matplotlib as mpl
    from matplotlib.lines import Line2D

    cell = pd.read_csv(T / "esmc_layer_by_cell.csv")
    sl = pd.read_csv(T / "esmc_layer_selection_heldout.csv")
    NL = {"esmc_300m": 30, "esmc_600m": 36}

    fig = plt.figure(figsize=(S.W2, 96 * S.MM))
    if hasattr(fig, "set_layout_engine"):
        fig.set_layout_engine("none")
    else:
        fig.set_tight_layout(False)
        fig.set_constrained_layout(False)
    H, Y0 = 0.300, 0.585
    axH1 = fig.add_axes([0.098, Y0, 0.335, H])
    axH2 = fig.add_axes([0.462, Y0, 0.335, H])
    axCB = fig.add_axes([0.815, Y0, 0.015, H])
    axB = fig.add_axes([0.098, 0.093, 0.330, 0.305])
    axC = fig.add_axes([0.585, 0.093, 0.355, 0.305])

    models = [m for m in MODEL_ORDER if m in cell["model"].unique()]
    NB = 12
    edges = np.linspace(0, 1, NB + 1)
    mats = {}
    for sz in ("esmc_600m", "esmc_300m"):
        sub = cell[cell["esmc"] == sz].copy()
        sub["frac"] = sub["layer"] / (NL[sz] - 1)
        sub["bin"] = np.clip(np.digitize(sub["frac"], edges) - 1, 0, NB - 1)
        M = (sub.pivot_table(index="model", columns="bin", values="spearman",
                             aggfunc="mean")
                .reindex(index=models, columns=range(NB)))
        mats[sz] = M
    vlo = min(float(m.to_numpy().min()) for m in mats.values())
    vhi = max(float(m.to_numpy().max()) for m in mats.values())

    for ax, sz, title in ((axH1, "esmc_600m", "ESMC 600M"),
                          (axH2, "esmc_300m", "ESMC 300M")):
        cmap = mpl.colormaps["crest"].with_extremes(bad="#e8e8e8")
        im = ax.imshow(np.ma.masked_invalid(mats[sz].to_numpy()), aspect="auto",
                       cmap=cmap, vmin=vlo, vmax=vhi,
                       extent=[0, 100, len(models) - 0.5, -0.5])
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_title(f"{title}, {NL[sz]} layers", fontsize=S.FS_TITLE)
        ax.set_xlabel("Depth through the stack (%)")
        ax.tick_params(length=0)
        med = 100 * (sl[sl["esmc"] == sz]["layer_picked"] / (NL[sz] - 1)).median()
        ax.axvline(med, color="#ffffff", linewidth=1.4, zorder=3)
        ax.axvline(med, color="#111111", linewidth=0.7, linestyle=(0, (2, 1.6)),
                   zorder=4)
    axH1.set_yticks(range(len(models)))
    axH1.set_yticklabels([S.MODEL_LABEL.get(m, m) for m in models])
    axH2.set_yticks([])
    axH1.legend(handles=[Line2D([], [], color="#111111", linewidth=0.9,
                                linestyle=(0, (2, 1.6)), label="Median selected layer"),
                         mpl.patches.Patch(facecolor="#e8e8e8", edgecolor="none",
                                           label="Not run")],
                loc="lower left", bbox_to_anchor=(0.0, 1.13), ncol=2,
                fontsize=S.FS_SMALL, handlelength=1.6, handletextpad=0.4,
                columnspacing=1.4)
    cb = fig.colorbar(im, cax=axCB)
    cb.set_label("Spearman $\\rho$ (held out)", fontsize=S.FS_LABEL)
    cb.ax.tick_params(labelsize=S.FS_TICK)
    cb.outline.set_linewidth(0.6)

    for sz, col in (("esmc_600m", S.OKABE_ITO["blue"]),
                    ("esmc_300m", S.OKABE_ITO["sky"])):
        v = 100 * sl[sl["esmc"] == sz]["layer_picked"] / (NL[sz] - 1)
        axB.hist(v, bins=np.linspace(0, 100, 15), alpha=0.66, color=col,
                 label=SIZE_LABEL[sz], zorder=3)
    axB.set_xlabel("Depth of the selected layer (%)")
    axB.set_ylabel("Cells")
    axB.set_xlim(0, 100)
    S.light_grid(axB, "y")
    axB.legend(loc="upper right", fontsize=S.FS_SMALL)
    frac_early = 100 * float(
        ((sl["layer_picked"] / sl["esmc"].map(lambda z: NL[z] - 1)) <= 0.25).mean())
    axB.annotate(f"{frac_early:.0f}% of cells select a layer\nin the first quarter "
                 f"of the stack",
                 xy=(0.30, 0.62), xycoords="axes fraction", fontsize=S.FS_SMALL,
                 color="#444444", ha="left", va="top", linespacing=1.45)

    y = np.arange(len(models))
    for k, (col, lab_, colr) in enumerate((
            ("gain_insample", "Best layer in sample", "#b4b4b4"),
            ("gain_heldout", "Selected on held-out data", S.OKABE_ITO["vermillion"]))):
        med = np.array([sl[sl["model"] == m][col].median() for m in models])
        q1 = np.array([sl[sl["model"] == m][col].quantile(0.25) for m in models])
        q3 = np.array([sl[sl["model"] == m][col].quantile(0.75) for m in models])
        axC.errorbar(med, y + (k - 0.5) * 0.34, xerr=[med - q1, q3 - med], fmt="o",
                     markersize=4.2, linewidth=1.2, color=colr, label=lab_, zorder=3)
    axC.axvline(0, color="#333333", linewidth=0.9, zorder=1)
    axC.set_yticks(y)
    axC.set_yticklabels([S.MODEL_LABEL.get(m, m) for m in models])
    axC.set_ylim(len(models) - 0.4, -0.6)
    axC.set_xlabel("Spearman gained over the final layer")
    S.light_grid(axC, "x")
    gap = float(sl["gain_insample"].median() - sl["gain_heldout"].median())
    axC.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2,
               fontsize=S.FS_SMALL, handletextpad=0.3, columnspacing=1.2,
               title=f"gap between them is the selection bias, {gap:+.2f}",
               title_fontsize=S.FS_SMALL)

    S.fig_panel_label(fig, "a", 0.006, 0.985)
    S.fig_panel_label(fig, "b", 0.006, 0.470)
    S.fig_panel_label(fig, "c", 0.497, 0.470)
    with mpl.rc_context({"savefig.pad_inches": 0.02}):
        S.savefig(fig, "FigE2_esmc_layers")
    print("  FigE2_esmc_layers")


def main() -> int:
    d = parse()
    out = tables(d)
    figure(d)
    (T / "esmc_layer_summary.json").write_text(
        __import__("json").dumps(out, indent=2, default=float) + "\n")
    print(f"\n  wrote results/tables/esmc_layer_summary.json ({len(out)} values)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
