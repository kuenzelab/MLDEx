# MLDEx - Supplementary figure: the transfer gap under stricter held-out schemes
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Supplementary figure: the transfer gap under stricter held-out schemes.

Reads G1_group_transfer_summary.csv / _folds.csv from tools/mldex_group_transfer.py and draws
the leaderboard-rule transfer gap under three schemes -- leave one landscape out, hold
same-protein landscapes out together, and also hold the two same-study stability domains out
together -- with landscape-bootstrap intervals and the per-fold values behind them.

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

LABEL = {"landscape": "leave one\nlandscape out", "protein": "same protein\nheld out together",
         "study": "also same\nstudy"}
ORDER = ["landscape", "protein", "study"]
RNG = np.random.default_rng(3)


def main():
    S_ = pd.read_csv(f"{D}/G1_group_transfer_summary.csv")
    F = pd.read_csv(f"{D}/G1_group_transfer_folds.csv")
    fig, axes = plt.subplots(1, 2, figsize=(S.W2, 72 * S.MM))
    for ax, budget in zip(axes, ("400 assays", "100 assays")):
        s = S_[S_["budget"] == budget].set_index("scheme").loc[ORDER]
        f = F[F["budget"] == budget]
        x = np.arange(len(ORDER))
        ax.axhline(0, color="0.6", lw=0.8)
        for i, sch in enumerate(ORDER):
            v = 100 * f[f["scheme"] == sch]["leader_gap"].to_numpy()
            ax.scatter(np.full(len(v), i) + RNG.normal(0, 0.055, len(v)), v, s=11,
                       color=OI["blue"], alpha=0.45, lw=0, zorder=2)
        ax.errorbar(x, s["leader_gap_pp"],
                    yerr=[s["leader_gap_pp"] - s["leader_lo"], s["leader_hi"] - s["leader_gap_pp"]],
                    fmt="o", ms=5.5, color=OI["vermillion"], capsize=3, lw=1.4, zorder=4)
        for i, sch in enumerate(ORDER):
            ax.annotate(f"{s.loc[sch, 'leader_gap_pp']:.1f}", (i, s.loc[sch, "leader_gap_pp"]),
                        xytext=(7, 0), textcoords="offset points", fontsize=S.FS_SMALL,
                        va="center", color=OI["vermillion"])
        ax.set_xticks(x)
        ax.set_xticklabels([f"{LABEL[s_]}\n({int(s.loc[s_, 'folds'])} folds)" for s_ in ORDER],
                           fontsize=S.FS_SMALL + 0.5)
        ax.set_xlim(-0.5, len(ORDER) - 0.4)
        ax.set_ylabel("transfer gap (percentage points)" if budget == "400 assays" else "")
        ax.set_title(budget, fontsize=S.FS_LABEL, loc="left")
        S.light_grid(ax)
    S.panel_label(axes[0], "a", dx=-0.16)
    S.panel_label(axes[1], "b", dx=-0.10)
    fig.savefig(os.path.join(PREVIEW, "figS10_group_transfer.png"), dpi=200)
    S.savefig(fig, "figS10_group_transfer", si=True)
    print("wrote figS10_group_transfer")


if __name__ == "__main__":
    main()
