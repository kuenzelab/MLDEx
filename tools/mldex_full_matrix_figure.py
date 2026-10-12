# MLDEx - Every representation against every landscape, one panel per regression model
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Every representation against every landscape, one panel per regression model.

The main text and the existing supplementary grid both show only the leading combinations.
This gives the complete picture the design supports: all 28 representations (protein language
models, structure-based encoders, substitution matrices, physicochemical descriptors, one-hot,
and the site-restricted and delta variants) crossed with all 8 analysed regression models,
scored on each of the 16 landscapes, at every assay budget the corpus reports.

ESM-C is included here, unlike in the comparisons that rank combinations against one another,
where it is excluded as pre-registered because its read-out layer was tuned per landscape. It
is marked in the representation labels so a reader cannot mistake it for a like-for-like entry.

One figure per budget: figS7_all_combos_A100, figS8_all_combos_A200, figS9_all_combos_A400,
plus a long-form CSV of every cell.

Usage:
    python tools/mldex_full_matrix_figure.py --runs results/derived/mldex_runs.parquet

Author: Raj
License: MIT
"""
import argparse
import importlib.util
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "s16style", os.path.join(HERE, "..", "src", "mldex", "analysis", "style.py"))
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
S.apply_style()

PREVIEW = os.path.join(HERE, "..", "results", "previews")
DERIVED = os.path.join(HERE, "..", "results", "derived", "final")
os.makedirs(PREVIEW, exist_ok=True)

MODELS = ["linear", "ridge", "elastic_net", "svr", "rf", "lightgbm", "xgboost", "mlp"]
LIB_LABEL = {"GB1pairs": "GB1 pairs", "PARD3b": "ParD3b", "PARD3": "ParD3"}
BUDGETS = [("prim_at_100", 100, "figS7_all_combos_A100"),
           ("prim_at_200", 200, "figS8_all_combos_A200"),
           ("prim_at_400", 400, "figS9_all_combos_A400")]


def lib(x):
    return LIB_LABEL.get(x, x)


def build(runs):
    """Mean success per representation, model and landscape, greedy acquisition."""
    d = runs[(runs["acquisition"] == "greedy") & (~runs["prim_at_start"])
             & (runs["model"].isin(MODELS))]
    rows = []
    for ep, A, _ in BUDGETS:
        t = d.groupby(["embedding", "model", "dataset"])[ep].mean().reset_index()
        t = t.rename(columns={ep: "success"})
        t["assays"] = A
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


def panel_order(long):
    """Representations grouped by family, landscapes by overall difficulty."""
    embs = sorted(long["embedding"].unique(),
                  key=lambda e: (S.FAMILY_ORDER.index(S.EMB_FAMILY[e]),
                                 S.EMB_LABEL.get(e, e).lower()))
    libs = (long.groupby("dataset")["success"].mean().sort_values(ascending=False).index.tolist())
    return embs, libs


def draw(long, ep, A, stem, embs, libs):
    sub = long[long["assays"] == A]
    # 4 x 2 rather than 2 x 4: with only two panel rows each panel is twice as tall, so the
    # 28 representation labels have room to be legible in print
    ncol, nrow = 4, 2
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.5, 8.6))
    axes = axes.ravel()
    im = None
    for k, model in enumerate(MODELS):
        ax = axes[k]
        m = (sub[sub["model"] == model]
             .pivot(index="embedding", columns="dataset", values="success")
             .reindex(index=embs, columns=libs))
        im = ax.imshow(100 * m.to_numpy(), aspect="auto", cmap=S.SEQ_CMAP, vmin=0, vmax=100)
        ax.set_xticks(range(len(libs)))
        ax.set_yticks(range(len(embs)))
        ax.set_xticklabels([lib(x) for x in libs] if k >= len(MODELS) - ncol else [],
                           rotation=90, fontsize=5.6)
        ax.set_yticklabels([S.EMB_LABEL.get(e, e) + (" *" if e == "esmc_600m" else "")
                            for e in embs] if k % ncol == 0 else [], fontsize=6.0)
        ax.set_title(S.MODEL_LABEL[model], fontsize=S.FS_SMALL + 1, loc="left", pad=2)
        # a family separator keeps 28 rows readable
        fam = [S.EMB_FAMILY[e] for e in embs]
        for i in range(1, len(embs)):
            if fam[i] != fam[i - 1]:
                ax.axhline(i - 0.5, color="white", lw=0.9)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=axes.tolist(), fraction=0.016, pad=0.015)
    cb.set_label("campaigns reaching a top-0.1-percentile variant (%)",
                 fontsize=S.FS_SMALL + 0.5)
    cb.ax.tick_params(labelsize=S.FS_SMALL)
    S.savefig(fig, stem, si=True)
    fig2 = None
    print("wrote", stem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/derived/mldex_runs.parquet")
    a = ap.parse_args()
    runs = pd.read_parquet(a.runs, columns=["embedding", "model", "dataset", "acquisition",
                                            "prim_at_start", "prim_at_100", "prim_at_200",
                                            "prim_at_400"])
    long = build(runs)
    os.makedirs(DERIVED, exist_ok=True)
    out = os.path.join(DERIVED, "E6_all_combos_by_library.csv")
    long.to_csv(out, index=False)
    print(f"wrote {out}: {len(long)} cells, "
          f"{long['embedding'].nunique()} representations x {long['model'].nunique()} models "
          f"x {long['dataset'].nunique()} landscapes x {long['assays'].nunique()} budgets")
    embs, libs = panel_order(long)
    for ep, A, stem in BUDGETS:
        draw(long, ep, A, stem, embs, libs)


if __name__ == "__main__":
    main()
