#!/usr/bin/env python3
# MLDEx - ESMC results, on the legacy (thesis) benchmark, kept out of the paper's population
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""ESMC results, on the legacy (thesis) benchmark, kept out of the paper's population.

WHY THIS IS A SEPARATE SCRIPT AND A SEPARATE NAMESPACE
------------------------------------------------------
ESMC was never run in the campaign the manuscript analyses. It exists only in the earlier
thesis benchmark, Results/runs_results_final.csv, which is a different design:

                        mldex (the paper)        legacy (has ESMC)
    representations     24, no ESMC                  7, incl. esmc_600m
    regressors          9 (ridge, xgboost, GP, mlp)  6 (fnn; no ridge/xgboost/GP)
    acquisition         greedy, EI, random           greedy only
    replication         3 seeds                      10 repeats
    n_start             <= 1000, balanced            includes 3000
    completion          complete-case, 4 lost        2,515 runs still unfinished

Appending these rows to mldex_master.csv would not "add ESMC to the results". It would
destroy the properties every claim in the manuscript is screened against: the balanced
block, the 192 scenarios, and the 9.14 pp resolution computed from them. ESMC would enter
at one acquisition policy and ten repeats against three and three, on a regressor panel
that overlaps in five of nine levels.

What can be done honestly, and is done here:

  1. ESMC is scored inside the legacy benchmark, where it has a matched comparison set.
  2. A BRIDGE is computed on the 5 representations x 5 regressors that both benchmarks
     share, greedy only, n_start <= 1000. That gives the offset between the two designs
     and places ESMC's legacy standing on a scale the reader of the paper recognises.
  3. Everything is written under an `esmc_legacy_` prefix and injects no macro into
     numbers.tex, so the manuscript is untouched until asked for.

Unfinished runs are handled twice: excluded (primary, matching the legacy table's own
convention) and counted as failures (conservative).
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
FIG = S.ROOT / "manuscript" / "paper" / "figures"
LEGACY = S.ROOT / "Results" / "runs_results_final.csv"
RNG = np.random.default_rng(20260729)

SHARED_REPR = ["one_hot", "blosum50", "blosum90", "georgiev", "prost_t5"]
SHARED_REGR = ["linear", "elastic_net", "svr", "rf", "lightgbm"]
LEG_LABEL = {**S.EMB_LABEL, "esmc_600m": "ESMC 600M", "mpnn_probs": "ProteinMPNN"}


def save(df, name):
    df.to_csv(T / name, index=False)
    print(f"  wrote results/tables/{name:<44} {len(df):>5,} rows")
    return df


def load_legacy() -> pd.DataFrame:
    d = pd.read_csv(LEGACY)
    d = d.rename(columns={"n_Gain": "n_gain", "n_Start": "n_start"})
    d["done"] = d["result"].isin(["success", "failure"])
    d["success"] = (d["result"] == "success").astype(int)
    return d


def legacy_tables(d: pd.DataFrame) -> dict:
    print("=" * 78)
    print("ESMC ON THE LEGACY BENCHMARK")
    print("=" * 78)
    n_open = int((~d["done"]).sum())
    print(f"  legacy runs: {len(d):,}   unfinished: {n_open:,} "
          f"({100 * n_open / len(d):.1f} %)")

    fin = d[d["done"]]
    rows = []
    for (emb, mdl), g in fin.groupby(["embedding", "model"], observed=True):
        ga = d[(d["embedding"] == emb) & (d["model"] == mdl)]
        lo, hi = S.wilson_ci(g["success"].sum(), len(g))
        rows.append({"embedding": emb, "model": mdl,
                     "n_done": len(g), "n_success": int(g["success"].sum()),
                     "success_excl_open": g["success"].mean(),
                     "success_open_as_failure": ga["success"].sum() / len(ga),
                     "n_open": int((~ga["done"]).sum()),
                     "wilson_lo": float(lo), "wilson_hi": float(hi)})
    combo = save(pd.DataFrame(rows).sort_values("success_excl_open", ascending=False),
                 "esmc_legacy_success_by_combination.csv")

    rows = []
    for (emb, ds), g in fin.groupby(["embedding", "dataset"], observed=True):
        rows.append({"embedding": emb, "dataset": ds, "n_done": len(g),
                     "success_excl_open": g["success"].mean()})
    lib = save(pd.DataFrame(rows), "esmc_legacy_success_by_library.csv")

    e = combo[combo["embedding"] == "esmc_600m"]
    marg = (fin.groupby("embedding")["success"].mean().sort_values(ascending=False))
    print("\n  representation marginals in the legacy benchmark (greedy, open excluded):")
    for k, v in marg.items():
        star = "  <-- ESMC" if k == "esmc_600m" else ""
        print(f"    {LEG_LABEL.get(k, k):<14} {100 * v:5.1f} %{star}")
    rank = list(marg.index).index("esmc_600m") + 1
    print(f"\n  ESMC best combination: {LEG_LABEL['esmc_600m']} x "
          f"{S.MODEL_LABEL[e.iloc[0]['model']]} at "
          f"{100 * e.iloc[0]['success_excl_open']:.1f} %")
    print(f"  ESMC marginal rank among {len(marg)} legacy representations: {rank}")
    return {"esmc_legacy_rank": rank, "esmc_legacy_n_repr": int(len(marg)),
            "esmc_legacy_marginal": float(marg["esmc_600m"]),
            "esmc_legacy_best_model": str(e.iloc[0]["model"]),
            "esmc_legacy_best_success": float(e.iloc[0]["success_excl_open"]),
            "esmc_legacy_n_open": n_open}


def bridge(d: pd.DataFrame) -> dict:
    """Offset between the two benchmarks on the cells they share."""
    print("\n" + "=" * 78)
    print("BRIDGE: cells present in BOTH benchmarks")
    print("=" * 78)
    cur = S.load_runs()
    cur = cur[(cur["acquisition"] == "greedy")
              & cur["embedding"].isin(SHARED_REPR)
              & cur["model"].isin(SHARED_REGR)]
    leg = d[d["done"] & (d["n_start"] <= S.PRIMARY_NSTART_MAX)
            & d["embedding"].isin(SHARED_REPR) & d["model"].isin(SHARED_REGR)]
    print(f"  shared cells: {len(SHARED_REPR)} representations x "
          f"{len(SHARED_REGR)} regressors, greedy, n_start <= "
          f"{S.PRIMARY_NSTART_MAX}")
    print(f"  current runs {len(cur):,}   legacy runs {len(leg):,}")

    rows = []
    for emb in SHARED_REPR:
        for mdl in SHARED_REGR:
            c = cur[(cur["embedding"] == emb) & (cur["model"] == mdl)]
            l = leg[(leg["embedding"] == emb) & (leg["model"] == mdl)]
            if len(c) and len(l):
                rows.append({"embedding": emb, "model": mdl,
                             "current": c["success"].mean(),
                             "legacy": l["success"].mean(),
                             "n_current": len(c), "n_legacy": len(l)})
    b = pd.DataFrame(rows)
    b["delta_pp"] = 100 * (b["legacy"] - b["current"])
    save(b, "esmc_legacy_bridge_shared_cells.csv")

    off = float(b["delta_pp"].median())
    iqr = (float(b["delta_pp"].quantile(0.25)), float(b["delta_pp"].quantile(0.75)))
    mx = float(b["delta_pp"].abs().max())
    r = float(np.corrcoef(b["current"], b["legacy"])[0, 1])
    print(f"\n  median offset legacy - current: {off:+.1f} pp "
          f"(IQR {iqr[0]:+.1f} to {iqr[1]:+.1f})")
    print(f"  correlation across the {len(b)} shared cells: r = {r:.3f}")
    print(f"  largest single-cell disagreement: {mx:.1f} pp")
    print("  Read: the two designs agree on average but not cell by cell. A legacy")
    print("  number can be quoted as an estimate on the current scale only with an")
    print(f"  uncertainty of order {mx:.0f} pp, which is wider than this paper's")
    print("  resolution, so ESMC cannot be ranked against the 24 representations.")
    return {"esmc_bridge_offset_pp": off, "esmc_bridge_r": r,
            "esmc_bridge_iqr_lo": iqr[0], "esmc_bridge_iqr_hi": iqr[1],
            "esmc_bridge_max_abs_pp": mx, "esmc_bridge_n_cells": int(len(b))}


def figures(d: pd.DataFrame) -> None:
    """figures.
    
    Notes:
        - one legend for the whole figure, below the panels: inside panel a it lands on
          the
    """
    print("\n" + "=" * 78)
    print("FIGURES")
    print("=" * 78)
    fin = d[d["done"]]
    combo = pd.read_csv(T / "esmc_legacy_success_by_combination.csv")
    b = pd.read_csv(T / "esmc_legacy_bridge_shared_cells.csv")

    fig = plt.figure(figsize=(175 * S.MM, 84 * S.MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.20, 1.0, 0.92], wspace=0.34)
    axA, axB, axC = (fig.add_subplot(gs[0, i]) for i in range(3))

    piv = combo.pivot(index="embedding", columns="model", values="success_excl_open")
    order = piv.mean(axis=1).sort_values().index
    x = np.arange(len(order))
    for mdl in [m for m in ["linear", "elastic_net", "svr", "rf", "lightgbm", "fnn"]
                if m in piv.columns]:
        axA.plot(100 * piv.loc[order, mdl], x, marker="o", markersize=4,
                 linestyle="", label=S.MODEL_LABEL.get(mdl, mdl))
    axA.plot(100 * piv.loc[order].mean(axis=1), x, color="#111111", linewidth=1.4,
             zorder=1, label="Mean")
    axA.set_yticks(x)
    axA.set_yticklabels([LEG_LABEL.get(e, e) for e in order])
    for t, e in zip(axA.get_yticklabels(), order):
        if e == "esmc_600m":
            t.set_fontweight("bold")
    i_esmc = list(order).index("esmc_600m")
    axA.axhspan(i_esmc - 0.5, i_esmc + 0.5, color=S.OKABE_ITO["yellow"], alpha=0.30,
                zorder=0)
    axA.set_xlim(15, None)
    axA.set_xlabel("Campaigns reaching the target (%)")
    axA.set_ylabel("Representation")
    axA.set_title("Legacy benchmark, greedy only", fontsize=S.FS_TITLE)
    S.light_grid(axA, "x")
    h, lab = axA.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, -0.055),
               ncol=len(lab), fontsize=S.FS_SMALL, columnspacing=1.3,
               handletextpad=0.4)

    lib = pd.read_csv(T / "esmc_legacy_success_by_library.csv")
    lp = lib.pivot(index="dataset", columns="embedding", values="success_excl_open")
    xx = np.arange(len(S.DATASET_ORDER))
    for e in lp.columns:
        is_esmc = e == "esmc_600m"
        axB.plot(xx, 100 * lp.loc[S.DATASET_ORDER, e], marker="o" if is_esmc else "",
                 markersize=5, linewidth=2.0 if is_esmc else 1.0,
                 color=S.OKABE_ITO["vermillion"] if is_esmc else "#c0c0c0",
                 zorder=3 if is_esmc else 1,
                 label=LEG_LABEL.get(e, e) if is_esmc else None)
    axB.set_xticks(xx)
    axB.set_xticklabels(S.DATASET_ORDER)
    axB.set_xlabel("Library (easiest to hardest)")
    axB.set_ylabel("Campaigns reaching the target (%)")
    axB.set_title("ESMC against the other six", fontsize=S.FS_TITLE)
    axB.set_ylim(0, None)
    S.light_grid(axB, "y")
    axB.legend(loc="upper right", fontsize=S.FS_SMALL)
    axB.annotate("grey: the other six\nlegacy representations",
                 xy=(0.03, 0.06), xycoords="axes fraction", fontsize=S.FS_SMALL,
                 color="#666666", va="bottom", linespacing=1.4)

    axC.scatter(100 * b["current"], 100 * b["legacy"], s=26,
                c=[S.FAMILY_COLOR[S.EMB_FAMILY[e]] for e in b["embedding"]],
                zorder=3, linewidths=0)
    lim = [0, 100]
    axC.plot(lim, lim, color="#333333", linewidth=0.9, linestyle=(0, (4, 2)), zorder=2)
    axC.set_xlim(20, 95); axC.set_ylim(20, 95)
    axC.set_xlabel("Success, this study (%)", labelpad=2)
    axC.set_ylabel("Success, legacy benchmark (%)")
    axC.set_title(f"Shared cells (n = {len(b)})", fontsize=S.FS_TITLE)
    S.light_grid(axC, "y"); S.light_grid(axC, "x")
    off = float(b["delta_pp"].median())
    mx = float(b["delta_pp"].abs().max())
    axC.annotate(f"median offset {off:+.1f} pp,\nbut up to {mx:.0f} pp\nin a single cell",
                 xy=(0.05, 0.95), xycoords="axes fraction", va="top", ha="left",
                 fontsize=S.FS_SMALL, color="#444444", linespacing=1.45)

    S.panel_labels_outer(fig, [axA, axB, axC], ["a", "b", "c"])
    import matplotlib as mpl
    with mpl.rc_context({"savefig.pad_inches": 0.02}):
        S.savefig(fig, "FigE1_esmc_legacy")
    print("  FigE1_esmc_legacy")


def main() -> int:
    """main.
    
    Notes:
        - must not become injectable macros until the manuscript is asked to carry them.
    """
    d = load_legacy()
    out = {}
    out.update(legacy_tables(d))
    out.update(bridge(d))
    figures(d)
    (T / "esmc_legacy_summary.json").write_text(
        __import__("json").dumps(out, indent=2, default=float) + "\n")
    print(f"\n  wrote results/tables/esmc_legacy_summary.json ({len(out)} values)")
    print("  numbers.json untouched: the manuscript does not yet carry ESMC.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
