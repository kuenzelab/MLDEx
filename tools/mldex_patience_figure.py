# MLDEx - Figure for the patience-free arm: the batch-size crossover without the stopping rule
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Figure for the patience-free arm: the batch-size crossover without the stopping rule.

Three panels. (a) landscape-balanced success against acquired assays for each batch size,
with every campaign running to 400 assays. (b) the batch-10 minus batch-100 difference at
each budget, with landscape-bootstrap intervals, crossing zero near 200 assays. (c) the same
contrast in the main corpus and in this arm, on the cells the two share, which shows the
plateau rule accounts for little of the reversal.

Reads results/derived/final/PAT_*.csv written by tools/mldex_patience.py.

Author: Raj
License: MIT
"""
import importlib.util
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "s16style", os.path.join(HERE, "..", "src", "mldex", "analysis", "style.py"))
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
S.apply_style()
OI = S.OKABE_ITO
D = os.path.join(HERE, "..", "results", "derived", "final")
PREVIEW = os.path.join(HERE, "..", "results", "previews")
os.makedirs(PREVIEW, exist_ok=True)

GAIN_COLOR = {10: OI["blue"], 20: OI["green"], 50: OI["orange"], 100: OI["vermillion"]}


def main():
    Sb = pd.read_csv(f"{D}/PAT_success_by_budget.csv")
    C = pd.read_csv(f"{D}/PAT_contrasts.csv")
    M = pd.read_csv(f"{D}/PAT_vs_main.csv")

    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.0))

    # (a) success against acquired assays, by batch size
    ax = axes[0]
    for g, d in Sb.groupby("n_gain"):
        d = d.sort_values("budget")
        ax.plot(d["budget"], 100 * d["success"], marker="o", ms=3.5,
                color=GAIN_COLOR[g], label=f"batch {g}")
    ax.set_xlabel("acquired assays")
    ax.set_ylabel("campaigns reaching\na target (%)")
    ax.set_xticks([100, 200, 300, 400])
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.set_title("a", loc="left", fontweight="bold")

    # (b) batch 10 minus batch 100, with the crossover
    ax = axes[1]
    ax.axhline(0, color="0.6", lw=0.8)
    ax.fill_between(C["budget"], C["lo_pp"], C["hi_pp"], color=OI["blue"], alpha=0.18, lw=0)
    ax.plot(C["budget"], C["diff_pp"], marker="o", ms=4, color=OI["blue"])
    # linear crossing of zero between the bracketing budgets
    for i in range(len(C) - 1):
        y0, y1 = C["diff_pp"].iloc[i], C["diff_pp"].iloc[i + 1]
        if y0 >= 0 > y1:
            x0, x1 = C["budget"].iloc[i], C["budget"].iloc[i + 1]
            xc = x0 + (x1 - x0) * y0 / (y0 - y1)
            ax.axvline(xc, color=OI["black"], ls=":", lw=1)
            ax.annotate(f"crossover\n{int(round(xc / 10) * 10)} assays", (xc, ax.get_ylim()[1]),
                        xytext=(4, -4), textcoords="offset points", fontsize=7,
                        va="top", ha="left")
    for _, r in C.iterrows():
        ax.annotate(f"{int(r.libs_favour_small)}/{int(r.n_libs)}", (r.budget, r.diff_pp),
                    xytext=(0, 7 if r.diff_pp > 0 else -12), textcoords="offset points",
                    fontsize=6.5, ha="center", color="0.3")
    ax.set_xlabel("acquired assays")
    ax.set_ylabel("batch 10 $-$ batch 100 (pp)")
    ax.set_xticks([100, 200, 300, 400])
    ax.set_title("b", loc="left", fontweight="bold")

    # (c) the same contrast with and without the plateau rule
    ax = axes[2]
    x = np.arange(len(M))
    w = 0.36
    ax.axhline(0, color="0.6", lw=0.8)
    ax.bar(x - w / 2, M["main_diff_pp"], w, color=OI["sky"], label="main corpus")
    ax.bar(x + w / 2, M["patience_free_diff_pp"], w, color=OI["blue"], label="patience-free")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(b)}" for b in M["budget"]])
    ax.set_xlabel("acquired assays")
    ax.set_ylabel("batch 10 $-$ batch 100 (pp)")
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    ax.set_title("c", loc="left", fontweight="bold")

    fig.savefig(os.path.join(PREVIEW, "fig6b_patience.png"), dpi=200)
    S.savefig(fig, "fig6b_patience")
    print("wrote fig6b_patience")


if __name__ == "__main__":
    main()
