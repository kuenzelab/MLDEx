#!/usr/bin/env python
# MLDEx - ΔΔG scientific decision report (Part 10, JCIM) — mandatory gate
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""ΔΔG scientific decision report (Part 10, JCIM) — mandatory gate.

Decides whether the ΔΔG (stability) filter should frame the paper as:
  A) stability-constrained MLDE (filter is primary),
  B) unfiltered primary (filter is not a validated fitness proxy here), or
  C) dual-primary (report both filtered and unfiltered).

Inputs:
  Data/Protein_Gym_Datasets/*.csv                 (ΔΔG, Norm_Score_1)
  analysis/output/ddg_sensitivity_summary.csv     (PHOT mini, optional/partial)
  analysis/output/ddg_sensitivity_mcnemar.csv     (paired McNemar, optional)

Outputs:
  analysis/output/ddg_decision_report.md
  analysis/output/ddg_decision_table.csv          (machine-readable resolved_decision A/B/C)

The resolved decision is consumed by Gate 1 of tools/jcim_prepare.py make-manifest
--stage stage1, which refuses to run without it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "Code"))
from src.metrics import pearson_correlation, spearman_correlation  # noqa: E402

DATA_DIR = REPO_ROOT / "Data" / "Protein_Gym_Datasets"
OUT_DIR = REPO_ROOT / "analysis" / "output"
DATASETS = ["GFP", "PHOT", "RASK", "YAP1"]
DELTA_PRIMARY = 0.5            # the current ΔΔG exclusion threshold
TARGET_FRACTIONS = [0.90, 0.95, 0.99]
SRCC_NEGLIGIBLE = 0.10        # |SRCC| below this => ΔΔG ~ uncorrelated with fitness


def _md_table(df):
    """Render a DataFrame as a GitHub markdown table without the tabulate dep."""
    cols = list(df.columns)
    head = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "|" + "---|" * len(cols)
    body = ["| " + " | ".join(str(v) for v in row) + " |"
            for row in df.itertuples(index=False, name=None)]
    return "\n".join([head, sep] + body)


def per_dataset_table():
    rows = []
    for ds in DATASETS:
        path = DATA_DIR / f"{ds}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if "ΔΔG" not in df.columns or "Norm_Score_1" not in df.columns:
            continue
        d = df[["ΔΔG", "Norm_Score_1"]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(d) < 3:
            continue
        ddg = d["ΔΔG"].to_numpy()
        score = d["Norm_Score_1"].to_numpy()
        max_score = score.max()
        included = score[ddg <= DELTA_PRIMARY]
        excluded = score[ddg > DELTA_PRIMARY]
        row = {
            "dataset": ds,
            "n": int(len(d)),
            "srcc_ddg_vs_fitness": spearman_correlation(score, ddg),
            "pearson_ddg_vs_fitness": pearson_correlation(score, ddg),
            "n_included": int(len(included)),
            "n_excluded": int(len(excluded)),
            "median_score_included": float(np.median(included)) if len(included) else np.nan,
            "median_score_excluded": float(np.median(excluded)) if len(excluded) else np.nan,
            "max_score": float(max_score),
        }
        for frac in TARGET_FRACTIONS:
            thr = frac * max_score
            top_mask = score >= thr
            n_top = int(top_mask.sum())
            n_top_excluded = int(((ddg > DELTA_PRIMARY) & top_mask).sum())
            row[f"top_{int(frac*100)}pct_total"] = n_top
            row[f"top_{int(frac*100)}pct_excluded_by_filter"] = n_top_excluded
        rows.append(row)
    return pd.DataFrame(rows)


def read_sensitivity():
    """Return (summary_df, mcnemar_df, available) from the PHOT mini, if present."""
    summ_p = OUT_DIR / "ddg_sensitivity_summary.csv"
    mcn_p = OUT_DIR / "ddg_sensitivity_mcnemar.csv"
    summ = pd.read_csv(summ_p) if summ_p.exists() else pd.DataFrame()
    mcn = pd.read_csv(mcn_p) if mcn_p.exists() else pd.DataFrame()
    return summ, mcn, (not summ.empty)


def sensitivity_signal(summary, mcnemar):
    """Summarise the PHOT mini: max |unfiltered-filtered| success diff & min McNemar p."""
    diff = np.nan
    min_p = np.nan
    if not mcnemar.empty:
        for col in ("absolute_success_rate_diff_unfiltered_minus_filtered",
                    "paired_seed_level_diff_mean"):
            if col in mcnemar.columns:
                diff = float(mcnemar[col].abs().max())
                break
        if "p_value" in mcnemar.columns and len(mcnemar):
            min_p = float(mcnemar["p_value"].min())
    return diff, min_p


def decide(per_ds, sens_available, succ_diff, min_p):
    mean_abs_srcc = float(per_ds["srcc_ddg_vs_fitness"].abs().mean()) if len(per_ds) else np.nan
    # does the filter remove any 95%-target variant in any dataset?
    excludes_top = bool((per_ds.get("top_95pct_excluded_by_filter", pd.Series(dtype=int)) > 0).any())
    material = (sens_available and (
        (not np.isnan(min_p) and min_p < 0.05) or (not np.isnan(succ_diff) and succ_diff >= 0.10)))

    reasons = [
        f"mean |SRCC(ΔΔG, fitness)| across datasets = {mean_abs_srcc:.3f} "
        f"({'negligible' if mean_abs_srcc < SRCC_NEGLIGIBLE else 'non-negligible'} vs {SRCC_NEGLIGIBLE})",
        f"filter excludes a 95%-target variant in >=1 dataset: {excludes_top}",
        f"PHOT sensitivity available: {sens_available}; "
        f"max |Δ success ratio| = {succ_diff if not np.isnan(succ_diff) else 'NA'}; "
        f"min McNemar p = {min_p if not np.isnan(min_p) else 'NA'}; material change: {material}",
    ]

    if excludes_top and material:
        decision = "C"
        reasons.append("→ filter removes top variants AND sensitivity is material → dual-primary (C).")
    elif (np.isnan(mean_abs_srcc) or mean_abs_srcc < SRCC_NEGLIGIBLE) and not material:
        decision = "B"
        reasons.append("→ ΔΔG ~ uncorrelated with fitness and no material sensitivity → unfiltered primary (B); "
                       "ΔΔG is only an optional stability-feasibility constraint, not a fitness proxy.")
    elif excludes_top and not material:
        decision = "C"
        reasons.append("→ filter removes top variants but sensitivity not (yet) material → dual-primary (C) "
                       "as the safe, non-circular choice.")
    else:
        decision = "A"
        reasons.append("→ ΔΔG carries fitness signal and filter does not discard top variants → "
                       "stability-constrained framing (A).")
    return decision, mean_abs_srcc, excludes_top, material, reasons


def main(argv=None):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    per_ds = per_dataset_table()
    if per_ds.empty:
        print("[ddg_decision] REFUSING: no dataset ΔΔG/Norm_Score_1 columns found.", file=sys.stderr)
        return 2
    summary, mcnemar, sens_available = read_sensitivity()
    succ_diff, min_p = sensitivity_signal(summary, mcnemar)
    decision, mean_abs_srcc, excludes_top, material, reasons = decide(
        per_ds, sens_available, succ_diff, min_p)

    table = per_ds.copy()
    table["resolved_decision"] = decision
    table["mean_abs_srcc"] = mean_abs_srcc
    table["sensitivity_available"] = sens_available
    table["sensitivity_material"] = material
    table.to_csv(OUT_DIR / "ddg_decision_table.csv", index=False)

    lines = ["# ΔΔG Scientific Decision Report (Part 10)", "",
             f"**Resolved decision: `{decision}`**  "
             "(A = stability-constrained, B = unfiltered primary, C = dual-primary)", "",
             "## Per-dataset ΔΔG vs fitness", "",
             _md_table(per_ds.round(4)), "",
             "## Decision reasoning", ""]
    lines += [f"- {r}" for r in reasons]
    lines += ["", "## Sensitivity (PHOT mini)", ""]
    if sens_available:
        lines.append(_md_table(summary.round(4)))
    else:
        lines.append("_PHOT ΔΔG sensitivity not yet aggregated (Part 4 still running). "
                     "Decision rests on the dataset-level ΔΔG-vs-fitness correlation and the "
                     "top-variant exclusion analysis; re-run this report after "
                     "`analysis/aggregate_ddg_sensitivity.py` completes to confirm._")
    lines += ["", "## Manuscript obligation", ""]
    if decision in ("B", "C"):
        lines.append("Because the filter is NOT primary (or only dual), the manuscript states that "
                     "ΔΔG is an optional stability-feasibility constraint, **not a validated fitness "
                     "proxy** in these datasets.")
    else:
        lines.append("Filter retained as primary (A): the manuscript must still state that ΔΔG is a "
                     "stability constraint and report the unfiltered sensitivity arm.")
    (OUT_DIR / "ddg_decision_report.md").write_text("\n".join(lines) + "\n")

    print(f"[ddg_decision] resolved_decision = {decision} "
          f"(mean|SRCC|={mean_abs_srcc:.3f}, excludes_top95={excludes_top}, material={material})")
    print(f"[ddg_decision] wrote ddg_decision_report.md + ddg_decision_table.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
