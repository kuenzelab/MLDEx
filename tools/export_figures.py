# MLDEx - Export every manuscript figure as PNG and PDF, named by its number in the paper
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Export every manuscript figure as PNG and PDF, named by its number in the paper.

The generator names files after what they show (fig3_selection, fig6b_patience), which no
longer matches the numbering in the manuscript. This copies both formats into one directory
under the manuscript's own numbering, so the set can be handed to a journal or a co-author
without anyone having to work out which file is which.

Usage:
    python tools/export_figures.py --out manuscript/figures_for_submission

Author: Raj
License: MIT
"""
import argparse
import os
import shutil

# manuscript number -> (generator stem, short description, main or SI)
MAIN = [
    ("01", "fig1_design", "factorial-benchmark-design"),
    ("02", "fig2_guidance", "what-guidance-buys"),
    ("03", "fig4_zeroshot", "zero-shot-comparator"),
    ("04", "fig2_transfer", "landscape-dependence-of-ranking"),
    ("05", "fig3_selection", "selection-rules"),
    ("06", "fig3_budget", "budget-rules"),
    ("07", "fig6b_patience", "batch-size-crossover-patience-free"),
    ("08", "fig4_plm", "language-model-features"),
    ("09", "fig7_family", "family-by-regressor"),
    ("10", "fig5_default", "cost-success-frontier"),
    ("11", "fig6_guide", "configuration-guide"),
]
SI = [
    ("S1", "figS3_start_contamination", "start-set-contamination"),
    ("S2", "figS4_heterogeneity", "heterogeneity-i2"),
    ("S3", "figS5_factor_sd", "factor-influence-per-landscape"),
    ("S4", "figS2_budget_by_library", "budget-curves-per-landscape"),
    ("S5", "figS6_crossover", "crossover-budget-per-landscape"),
    ("S6", "figS1_combo_by_library", "leading-combinations-per-landscape"),
    ("S7", "figS7_all_combos_A100", "all-combinations-per-landscape-100-assays"),
    ("S8", "figS8_all_combos_A200", "all-combinations-per-landscape-200-assays"),
    ("S9", "figS9_all_combos_A400", "all-combinations-per-landscape-400-assays"),
    ("S10", "figS10_group_transfer", "transfer-gap-under-landscape-grouping"),
]


def sources(root):
    """Where the generators put the figures, resolved exactly as mldex.analysis.style does.

    Notes:
        - A clone that carries no manuscript tree still builds every figure, into figures/;
          keeping one rule in both places is what stops the two from drifting apart.
    """
    env = os.environ.get("MLDEX_FIG_DIR")
    if env:
        return os.path.join(env, "main"), os.path.join(env, "si")
    if os.path.isdir(os.path.join(root, "manuscript", "paper")):
        return (os.path.join("manuscript", "paper", "figures"),
                os.path.join("manuscript", "supplementary", "figures"))
    return os.path.join("figures", "main"), os.path.join("figures", "si")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="manuscript/figures_for_submission")
    ap.add_argument("--root", default=".")
    a = ap.parse_args()
    out = os.path.join(a.root, a.out)
    src_main, src_si = sources(a.root)
    os.makedirs(out, exist_ok=True)
    missing, n = [], 0
    for group, src in ((MAIN, src_main), (SI, src_si)):
        for num, stem, desc in group:
            for ext in ("png", "pdf"):
                s = os.path.join(a.root, src, f"{stem}.{ext}")
                if not os.path.exists(s):
                    missing.append(s)
                    continue
                d = os.path.join(out, f"Figure_{num}_{desc}.{ext}")
                shutil.copy2(s, d)
                n += 1
    print(f"wrote {n} files to {out}")
    for m in missing:
        print(f"  MISSING {m}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
