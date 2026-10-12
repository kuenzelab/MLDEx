#!/usr/bin/env python3
# MLDEx - Generate LaTeX table bodies for the supplement directly from the result CSVs
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Generate LaTeX table bodies for the supplement directly from the result CSVs.

The supplement must not contain hand-typed rows any more than the main text contains
hand-typed numbers. Each function below emits the *body* of one table (the rows between
\\midrule and \\bottomrule) into manuscript/supplementary/tabfrag/, which the .tex
\\inputs. Column headers and captions stay in the .tex because they are prose.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

T = S.TABLES
FRAG = S.ROOT / "manuscript" / "supplementary" / "tabfrag"
FRAG.mkdir(parents=True, exist_ok=True)

TEXSAFE = str.maketrans({"_": r"\_", "&": r"\&", "%": r"\%", "#": r"\#"})


def esc(x) -> str:
    return str(x).translate(TEXSAFE)


def write(name: str, rows: list[str], colspec: str, header: str) -> None:
    """Emit a COMPLETE tabular.

    The fragment cannot be just the rows: \\input inside a tabular hits an
    end-of-file \\par and the following \\bottomrule raises "Misplaced \\noalign".
    Emitting the whole environment and \\input-ing it between \\caption and the
    end of the table keeps the rows generated and the caption hand-written.
    """
    out = [f"\\begin{{tabular}}{{{colspec}}}", r"\toprule", header, r"\midrule"]
    out += rows
    out += [r"\bottomrule", r"\end{tabular}"]
    (FRAG / f"{name}.tex").write_text("\n".join(out) + "\n")
    print(f"  wrote tabfrag/{name}.tex  ({len(rows)} rows)")


def f1(x) -> str:
    return "--" if pd.isna(x) else f"{float(x):.1f}"


def f2(x) -> str:
    return "--" if pd.isna(x) else f"{float(x):.2f}"


def f3(x) -> str:
    return "--" if pd.isna(x) else f"{float(x):.3f}"


def t_libacq() -> None:
    d = pd.read_csv(T / "si_success_by_library_acquisition.csv")
    p = d.pivot(index="dataset", columns="acquisition", values="success_ratio") * 100
    rows = []
    for ds in S.DATASET_ORDER:
        rows.append(f"{ds} & {f1(p.loc[ds, 'greedy'])} & {f1(p.loc[ds, 'ei'])} "
                    f"& {f1(p.loc[ds, 'random'])} \\\\")
    write("t_libacq", rows, "lccc",
          r"Library & Greedy & Expected improvement & Random \\")


def t_acqregr() -> None:
    d = pd.read_csv(T / "acquisition_by_regressor.csv").sort_values("delta_phot")
    rows = []
    for r in d.itertuples():
        lab = esc(S.MODEL_LABEL[r.model])
        rows.append(f"{lab} & {f1(r.greedy_pooled)} & {f1(r.ei_pooled)} & "
                    f"${f1(r.delta_pooled)}$ & {f1(r.greedy_phot)} & {f1(r.ei_phot)} & "
                    f"$+{f1(r.delta_phot)}$ \\\\")
    write("t_acqregr", rows, "lcccccc",
          r"\multicolumn{1}{l}{} & \multicolumn{3}{c}{Pooled over libraries} & "
          r"\multicolumn{3}{c}{PHOT only} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7} "
          r"Regressor & Greedy & EI & Change & Greedy & EI & Change \\")


def t_censor() -> None:
    d = pd.read_csv(T / "si_censoring_sensitivity_top15.csv")
    d = d.sort_values("success_censored_as_failure", ascending=False)
    rows = []
    for r in d.itertuples():
        rows.append(f"{esc(r.combo)} & {r.n_censored} & "
                    f"{f1(100*r.success_censored_as_failure)} & "
                    f"{f1(100*r.success_censored_excluded)} & "
                    f"{f1(100*r.success_censored_as_success)} & "
                    f"{f2(r.max_swing_pp)} \\\\")
    write("t_censor", rows, "lccccc",
          r"Combination & Censored & As failure & Excluded & As success & Swing (pp) \\")


def t_lodo() -> None:
    d = pd.read_csv(T / "robustness_leave_one_dataset_out.csv")
    rows = []
    for r in d.itertuples():
        rows.append(f"{r.held_out} & {f3(r.spearman_rank_corr)} & {f3(r.kendall_tau)} & "
                    f"{esc(r.top1_heldout)} & {'yes' if r.top1_unchanged else 'no'} \\\\")
    write("t_lodo", rows, "lcclc",
          r"Library held out & Spearman $\rho$ & Kendall $\tau$ & "
          r"New top combination & Unchanged \\")


def t_ddg() -> None:
    d = pd.read_csv(T / "library_properties.csv").set_index("dataset")
    rows = []
    for ds in S.DATASET_ORDER:
        r = d.loc[ds]
        rows.append(f"{ds} & {int(r.n_variants_raw):,} & {int(r.n_variants_filtered):,} & "
                    f"{int(r.n_target_variants_total)} & "
                    f"{int(r.n_target_variants_removed_by_filter)} & "
                    f"{f3(r.ddg_spearman_vs_fitness)} \\\\")
    write("t_ddg", rows, "lccccc",
          r"Library & Raw variants & After filter & Targets & Targets removed & "
          r"Spearman $\rho$ ($\Delta\Delta G$, fitness) \\")


def t_ddgmerged() -> None:
    """S14 and S18 merged, with the honest correlation first.

    Reporting what the filter removed and what it was defined on in two tables let the
    all-rows correlation -- which is dominated by variants carrying a placeholder zero and is
    therefore near zero by construction -- stand as the headline number. Merged, and the
    computed-values-only correlation leads: it is the one that says whether the criterion is
    informative where it exists.
    """
    L = pd.read_csv(T / "ddg_coverage_by_library.csv").set_index("dataset")
    P = pd.read_csv(T / "library_properties.csv").set_index("dataset")
    rows = []
    for ds in S.DATASET_ORDER:
        l, q = L.loc[ds], P.loc[ds]
        rows.append(
            f"{ds} & {int(q.n_variants_raw):,} & {int(q.n_variants_filtered):,} & "
            f"{int(q.n_target_variants_total)} & {int(q.n_target_variants_removed_by_filter)} & "
            f"{f2(100*l.frac_scored)} & {f3(l.rho_scored_only)} & {f3(l.rho_all_rows)} \\\\")
    write("t_ddgmerged", rows, "lccccccc",
          r"Library & Raw & After & Targets & Targets & Coverage & "
          r"\multicolumn{2}{c}{Spearman $\rho$} \\"
          "\n"
          r"\cmidrule(lr){7-8}"
          "\n"
          r" & variants & filter & & removed & (\%) & Computed & All rows \\")


def t_ddgcov() -> None:
    """Coverage of the DDG column, split by mutation count.

    The companion to t_ddg: that table says what the filter removed, this one says how
    many variants it was defined on. A variant with no computed value carries 0.0 and
    therefore passes a DDG <= 0.5 test by default.
    
    Notes:
        - the raw variant count is already the first column of Table S14 and is not
    """
    L = pd.read_csv(T / "ddg_coverage_by_library.csv").set_index("dataset")
    M = pd.read_csv(T / "ddg_coverage_by_mutation_count.csv")
    rows = []
    for ds in S.DATASET_ORDER:
        r = L.loc[ds]
        m = M[(M["dataset"] == ds) & (M["n_mut"] > 1)]
        s = M[(M["dataset"] == ds) & (M["n_mut"] == 1)]
        f_single = 100 * s["n_scored"].sum() / max(s["n"].sum(), 1)
        f_multi = 100 * m["n_scored"].sum() / max(m["n"].sum(), 1)
        rows.append(f"{ds} & {int(r.n_scored):,} & "
                    f"{f2(100*r.frac_scored)} & {f2(f_single)} & {f2(f_multi)} & "
                    f"{f2(r.ddg_min)} to {f2(r.ddg_max)} & "
                    f"{f3(r.rho_all_rows)} & {f3(r.rho_scored_only)} \\\\")
    write("t_ddgcov", rows, "lccccccc",
          r"Library & Computed & \multicolumn{3}{c}{Coverage (\%)}"
          r" & $\Delta\Delta G$ range & \multicolumn{2}{c}{Spearman $\rho$} \\"
          "\n"
          r"\cmidrule(lr){3-5}\cmidrule(lr){7-8}"
          "\n"
          r" & values & All & Singles & Multis & (kcal\,mol$^{-1}$) & All rows & Computed \\")


def t_seedpool() -> None:
    """The seed pool, and how much of it the sort's tie-break decides.

    The three pool-maximum columns apply the same documented rule --- most stable 30%
    first --- and differ only in how equal keys are ordered, so any spread between them is
    a property of the sort implementation rather than of the library.
    
    Notes:
        - weight by runs: n_start = 3000 carries far fewer runs than the other levels,
          so an
    """
    P = pd.read_csv(T / "seed_pool_composition.csv")
    P = P[P["n_start"] == 1000].set_index("dataset")
    G = pd.read_csv(T / "starting_set_scores.csv")
    G = (G.assign(w=G["frac_of_library_max"] * G["n_runs"])
         .groupby("dataset")[["w", "n_runs"]].sum())
    G["frac_of_library_max"] = G["w"] / G["n_runs"]
    rows = []
    for ds in S.DATASET_ORDER:
        r = P.loc[ds]
        rows.append(f"{ds} & {int(r.pool_size):,} & "
                    f"{f1(100*r.pool_frac_tied_zero)} & "
                    f"{f1(100*r.n_start_frac_of_pool)} & "
                    f"{f3(r.pool_fit_max_stable)} & {f3(r.pool_fit_max_quicksort)} & "
                    f"{f3(r.pool_fit_max_heapsort)} & "
                    f"{f1(100*G.loc[ds,'frac_of_library_max'])} \\\\")
    write("t_seedpool", rows, "lcccccccc",
          r"Library & Pool & Tied at & $\nstart$ as & "
          r"\multicolumn{3}{c}{Pool maximum fitness by sort kind} & Best start \\"
          "\n"
          r"\cmidrule(lr){5-7}"
          "\n"
          r" & size & $0.0$ (\%) & \% of pool & Stable & Quicksort & Heapsort & (\% of max) \\")


def t_startaudit() -> None:
    """Where each campaign begins, against the order-statistic null."""
    G = pd.read_csv(T / "starting_set_by_library_nstart.csv").set_index(["dataset", "n_start"])
    O = pd.read_csv(T / "starting_set_order_statistic.csv").set_index(["dataset", "n_start"])
    rows = []
    for ds in S.DATASET_ORDER:
        for ns in sorted(G.loc[ds].index):
            g, o = G.loc[(ds, ns)], O.loc[(ds, ns)]
            rows.append(f"{ds if ns == sorted(G.loc[ds].index)[0] else ''} & {int(ns):,} & "
                        f"{f3(g.start_best_mean)} & {f2(g.gap_pp_mean)} & "
                        f"{f3(o.expected_sample_max)} & {f3(o.residual)} & "
                        f"{f1(100*g.success)} \\\\")
        rows.append(r"\addlinespace")
    rows = rows[:-1]
    write("t_startaudit", rows, "lcccccc",
          r"Library & $\nstart$ & Best in & Gap to & Order-statistic & Residual & "
          r"Success \\"
          "\n"
          r" & & start & target (pp) & expectation & & (\%) \\")


def t_assays() -> None:
    """What each library and policy actually spent, and the random arm against its null."""
    A = pd.read_csv(T / "assay_accounting.csv")
    R = pd.read_csv(T / "random_arm_null.csv")
    rn = R.groupby("dataset")[["null_at_spent", "null_at_full_budget"]].mean()
    rows = []
    for ds in S.DATASET_ORDER:
        s = A[A["dataset"] == ds]
        for i, r in enumerate(s.itertuples()):
            null = (f"{f1(rn.loc[ds, 'null_at_spent'])} / "
                    f"{f1(rn.loc[ds, 'null_at_full_budget'])}"
                    if r.acquisition == "random" else "---")
            rows.append(f"{ds if i == 0 else ''} & {esc(S.ACQ_LABEL[r.acquisition])} & "
                        f"{int(r.median_cycles)} & {int(r.median_assays):,} & "
                        f"{r.total_assays/1e6:.1f} & {f1(100*r.success)} & {null} \\\\")
        rows.append(r"\addlinespace")
    rows = rows[:-1]
    write("t_assays", rows, "llccccc",
          r"Library & Policy & Median & Median & Total assays & Success & "
          r"Random null \\"
          "\n"
          r" & & cycles & assays & (millions) & (\%) & spent / full (\%) \\")


def t_acqmatched() -> None:
    """Greedy against expected improvement at matched acquisition budgets."""
    A = pd.read_csv(T / "acquisition_matched_budget.csv")
    rows = []
    for ds in S.DATASET_ORDER:
        rep = A[(A["dataset"] == ds) & (A["convention"] == "as_reported")].iloc[0]
        rows.append(f"{ds} & as terminated & --- & {f1(rep.greedy)} & {f1(rep.ei)} & "
                    f"{f2(rep.diff_pp)} & {f2(rep.lo)} to {f2(rep.hi)} \\\\")
        for b in (100, 200, 400):
            for conv, lab in (("censored_as_failure", "censored = failure"),
                              ("censored_excluded", "censored excluded")):
                r = A[(A["dataset"] == ds) & (A["budget_acquired"] == b)
                      & (A["convention"] == conv)].iloc[0]
                rows.append(f" & {lab} & {int(b)} & {f1(r.greedy)} & {f1(r.ei)} & "
                            f"{f2(r.diff_pp)} & {f2(r.lo)} to {f2(r.hi)} \\\\")
        rows.append(r"\addlinespace")
    rows = rows[:-1]
    write("t_acqmatched", rows, "llcccrc",
          r"Library & Basis & Acquired & Greedy & EI & EI $-$ greedy & 95\% interval \\"
          "\n"
          r" & & assays & (\%) & (\%) & (pp) & (pp) \\")


def t_spanoutcome() -> None:
    """Factor spans under the three defensible scorings of the outcome."""
    SP = pd.read_csv(T / "spans_by_outcome.csv")
    P = SP.pivot_table(index=["stratum", "quantity"], columns="outcome", values="eb_span")
    P["ratio"] = P.max(axis=1) / P.min(axis=1)
    QORD = ["batch 10->100", "regressor", "representation"]
    QLAB = {"batch 10->100": "Batch 10--100", "regressor": "Regressor",
            "representation": "Representation"}
    rows = []
    for st in ["pooled"] + S.DATASET_ORDER:
        for i, q in enumerate(QORD):
            r = P.loc[(st, q)]
            rows.append(f"{(st.capitalize() if st == 'pooled' else st) if i == 0 else ''} & "
                        f"{QLAB[q]} & {f2(r['success'])} & {f2(r['success_matched'])} & "
                        f"{f2(r['success_matched_excl'])} & {f1(r['ratio'])} \\\\")
        rows.append(r"\addlinespace")
    rows = rows[:-1]
    write("t_spanoutcome", rows, "llcccc",
          r"Stratum & Quantity & As & Matched, & Matched, & Ratio \\"
          "\n"
          r" & & terminated & censored = fail & censored out & max/min \\")


def t_hetscale() -> None:
    """B.2 heterogeneity across libraries, and B.3.1 the spans on a collapsible scale.
    
    Notes:
        - CR2-corrected, with the uncorrected I^2 kept alongside: the movement between
          the two
        - is the reason this study reports each factor's heterogeneity separately.
        - Both functionals, because the main text quotes the level-count-corrected one
          and
    """
    I = pd.read_csv(T / "heterogeneity_cr2.csv")
    rows = []
    for fac in ["representation", "regressor", "batch size", "acquisition",
                "initial set size"]:
        s = I[I["factor"] == fac].set_index("outcome")
        a, b = s.loc["success"], s.loc["success_matched"]
        rows.append(f"{fac.capitalize()} & {int(a.df)} & {f1(a.Q_cr2)} & "
                    f"{f1(a.i2_cr0)} & {f1(a.i2_cr2)} & "
                    f"{f1(a.i2_cr2_lo)}--{f1(a.i2_cr2_hi)} & "
                    f"{f1(b.Q_cr2)} & {f1(b.i2_cr0)} & {f1(b.i2_cr2)} & "
                    f"{f1(b.i2_cr2_lo)}--{f1(b.i2_cr2_hi)} \\\\")
    write("t_het", rows, "lccccccccc",
          r"Factor & df & \multicolumn{4}{c}{Cycle-terminated} & "
          r"\multicolumn{4}{c}{Assay-matched} \\"
          "\n"
          r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}"
          "\n"
          r" & & $Q$ & $I^2$ & $I^2$ & 95\% interval & "
          r"$Q$ & $I^2$ & $I^2$ & 95\% interval \\"
          "\n"
          r" & & & uncorr. & CR2 & (\%) & & uncorr. & CR2 & (\%) \\")

    R = pd.read_csv(T / "spans_risk_difference.csv")
    rows = []
    for st in ["pooled"] + S.DATASET_ORDER:
        s = R[R["stratum"] == st].set_index("quantity")
        dd = s.loc["regressor - representation"]
        star = "*" if (dd.ci_lo > 0 or dd.ci_hi < 0) else ""
        sdstar = "*" if (dd.sd_lo > 0 or dd.sd_hi < 0) else ""
        rows.append(f"{st.capitalize() if st == 'pooled' else st} & "
                    f"{f1(s.loc['representation'].span_pp)} & "
                    f"{f1(s.loc['regressor'].span_pp)} & "
                    f"{f1(dd.span_pp)}{star} & {f1(dd.ci_lo)} to {f1(dd.ci_hi)} & "
                    f"{f1(s.loc['representation'].between_level_sd_pp)} & "
                    f"{f1(s.loc['regressor'].between_level_sd_pp)} & "
                    f"{f2(dd.between_level_sd_pp)}{sdstar} & "
                    f"{f2(dd.sd_lo)} to {f2(dd.sd_hi)} \\\\")
    write("t_riskdiff", rows, "lcccccccc",
          r"Stratum & \multicolumn{4}{c}{Span over levels} & "
          r"\multicolumn{4}{c}{Between-level SD} \\"
          "\n"
          r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}"
          "\n"
          r" & Repr. & Regr. & Regr. $-$ repr. & 95\% interval & "
          r"Repr. & Regr. & Regr. $-$ repr. & 95\% interval \\")


def t_ranks() -> None:
    """Factor rank vectors with scenario-bootstrap probabilities."""
    R = pd.read_csv(T / "rank_probabilities.csv")
    ORD = ["acquisition policy", "batch size", "regressor", "representation",
           "initial set size"]
    rows = []
    for st in ["pooled"] + S.DATASET_ORDER:
        s = R[R["stratum"] == st].set_index("factor")
        for i, f in enumerate(ORD):
            r = s.loc[f]
            rows.append(f"{(st.capitalize() if st == 'pooled' else st) if i == 0 else ''} & "
                        f"{f.capitalize()} & {f3(r.partial_eta_sq)} & "
                        f"{int(r.observed_rank)} & "
                        + " & ".join(f2(r[f'p_rank_{k}']) for k in range(1, 6))
                        + " \\\\")
        rows.append(r"\addlinespace")
    rows = rows[:-1]
    write("t_ranks", rows, "llcccccccc",
          r"Stratum & Factor & Partial & Rank & \multicolumn{5}{c}{P(rank)} \\"
          "\n"
          r"\cmidrule(lr){5-9}"
          "\n"
          r" & & $\eta^2$ & & 1 & 2 & 3 & 4 & 5 \\")


def t_spansd() -> None:
    """B.3.2: the span against the between-level standard deviation.
    
    Notes:
        - The SD difference is small enough that two decimals do not reproduce the ratio
          the
        - main text quotes; give three, and give the ratio itself so it need not be
          recomputed.
    """
    A = pd.read_csv(T / "span_vs_between_level_sd.csv")
    rows = []
    for st in ["pooled"] + S.DATASET_ORDER:
        s = A[A["stratum"] == st].set_index("quantity")
        for i, q in enumerate(["representation", "regressor"]):
            r = s.loc[q]
            rows.append(f"{(st.capitalize() if st == 'pooled' else st) if i == 0 else ''} & "
                        f"{q.capitalize()} & {int(r.n_levels)} & {f2(r.span)} & "
                        f"{f2(r.span_lo)} to {f2(r.span_hi)} & {f2(r.between_level_sd)} & "
                        f"{f2(r.sd_lo)} to {f2(r.sd_hi)} \\\\")
        d1 = s.loc["regressor - representation (span)"]
        d2 = s.loc["regressor - representation (sd)"]
        rows.append(r" & \emph{difference} & --- & " + f"{f2(d1.span)} & "
                    f"{f2(d1.span_lo)} to {f2(d1.span_hi)} & {d2.span:.3f} & "
                    f"{d2.span_lo:.3f} to {d2.span_hi:.3f} \\\\")
        rows.append(r" & \emph{span / SD} & --- & \multicolumn{4}{c}{"
                    + f"{abs(d1.span / d2.span):.1f}" + r"} \\")
        rows.append(r"\addlinespace")
    rows = rows[:-1]
    write("t_spansd", rows, "llccccc",
          r"Stratum & Quantity & Levels & \multicolumn{2}{c}{Span} & "
          r"\multicolumn{2}{c}{Between-level SD} \\"
          "\n"
          r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}"
          "\n"
          r" & & & Median & 95\% interval & Median & 95\% interval \\")


def t_families() -> None:
    """One resolution bound per comparison family."""
    F = pd.read_csv(T / "resolution_by_family.csv")
    rows = []
    for r in F.itertuples():
        adj = f2(r.mde_adjusted_pp) if r.n_comparisons > 1 else "---"
        rows.append(f"{esc(r.family)} & {esc(r.pairing_unit)} & {int(r.n_clusters)} & "
                    f"{int(r.n_comparisons)} & {f2(r.median_se_pp)} & {f2(r.mde_pp)} & "
                    f"{adj} \\\\")
    write("t_families", rows, "llccccc",
          r"Comparison family & Pairing unit & Clusters & Tests & SE & MDE & Holm \\"
          "\n"
          r" & & & & (pp) & (pp) & (pp) \\")


def t_endpoint() -> None:
    """B.5.1: the headline contrasts under five endpoint definitions."""
    E = pd.read_csv(T / "endpoint_sensitivity.csv")
    D = pd.read_csv(T / "endpoint_definitions.csv").set_index(["dataset", "endpoint"])
    ORD = ["0.90 of max", "0.95 of max", "0.99 of max", "top 1%", "top 0.1%"]
    rows = []
    for e in ORD:
        s = E[E["endpoint"] == e].set_index("dataset")
        for i, ds in enumerate(S.DATASET_ORDER):
            r = s.loc[ds]
            rows.append(f"{e if i == 0 else ''} & {ds} & "
                        f"{int(D.loc[(ds, e), 'n_at_or_above'])} & "
                        f"{f1(r.success_pct)} & {f1(r.ei_minus_greedy)} & "
                        f"{f1(r.batch_ten_minus_hundred)} & {f1(r.censored_pct)} \\\\")
        rows.append(r"\addlinespace")
    rows = rows[:-1]
    write("t_endpoint", rows, "llccccc",
          r"Endpoint & Library & Targets & Success & EI $-$ greedy & "
          r"$\ngain$ 10 $-$ 100 & Censored \\"
          "\n"
          r" & & & (\%) & (pp) & (pp) & (\%) \\")


def t_extension() -> None:
    """ESM-C and SLAE against the block's representations."""
    R = pd.read_csv(T / "extension_representation_ranking.csv")
    P = pd.read_csv(T / "extension_per_library_rank.csv")
    ext = R[R["arm"] == "added later"].sort_values("rank")
    rows = []
    for r in ext.itertuples():
        pl = P[P["embedding"] == r.embedding].set_index("dataset")
        rows.append(f"{esc(r.embedding)} & {int(r.rank)} & {f1(r.success_pct)} & "
                    f"{f1(r.ci_lo)}--{f1(r.ci_hi)} & "
                    + " & ".join(str(int(pl.loc[ds, "rank"])) for ds in S.DATASET_ORDER)
                    + " \\\\")
    rows.append(r"\midrule")
    b = R[R["arm"] == "main campaign"]
    rows.append(f"\\emph{{best block representation}} & 1 & {f1(b.iloc[0].success_pct)} & "
                f"{f1(b.iloc[0].ci_lo)}--{f1(b.iloc[0].ci_hi)} & "
                + " & ".join("---" for _ in S.DATASET_ORDER) + " \\\\")
    write("t_extension", rows, "lccc" + "c" * len(S.DATASET_ORDER),
          r"Representation & Rank & Success & 95\% interval & "
          r"\multicolumn{4}{c}{Rank within library} \\"
          "\n"
          r"\cmidrule(lr){5-8}"
          "\n"
          r" & & (\%) & (\%) & " + " & ".join(S.DATASET_ORDER) + r" \\")


def t_xover() -> None:
    """Batch-size contrast against acquisition budget, and where it crosses zero."""
    C = pd.read_csv(T / "batch_crossover_curve.csv")
    X = pd.read_csv(T / "batch_crossover_points.csv").set_index("scope")
    budgets = sorted(C["budget"].unique())
    rows = []
    for scope in list(S.DATASET_ORDER) + ["pooled"]:
        g = C[C["scope"] == scope].set_index("budget")
        cells = []
        for b in budgets:
            r = g.loc[b]
            cells.append(f"{r.diff_pp:+.1f}" + ("$^{*}$" if r.excludes_zero else ""))
        xc = X.loc[scope, "crossover_assays"]
        lab = r"\emph{pooled}" if scope == "pooled" else scope
        if scope == "pooled":
            rows.append(r"\midrule")
        rows.append(f"{lab} & " + " & ".join(cells) + f" & {xc:.0f} \\\\")
    write("t_xover", rows, "l" + "c" * len(budgets) + "c",
          r"Library & \multicolumn{" + str(len(budgets)) +
          r"}{c}{Acquired assays} & Crossover \\"
          "\n"
          r"\cmidrule(lr){2-" + str(len(budgets) + 1) + r"}"
          "\n"
          r" & " + " & ".join(str(b) for b in budgets) + r" & (assays) \\")


def t_mcnemar_summary() -> None:
    """A verifiable summary of the 105 comparisons, not a pointer to a CSV.

    The non-detection among the leading combinations is a headline result and was supported
    in the PDF only by a caption. 105 rows will not fit, but the distribution of the effect
    sizes and adjusted p-values will, and that is what the claim rests on.
    
    Notes:
        - simpler: report |h| quantiles beside the adjusted p at the same rank
    """
    m = pd.read_csv(T / "mcnemar_top15_greedy.csv")
    h = m["cohens_h"].abs()
    q = [("min", h.min()), ("25th percentile", h.quantile(.25)),
         ("median", h.median()), ("75th percentile", h.quantile(.75)),
         ("max", h.max())]
    rows = [f"{lab} & {v:.3f} & {2*(1-0.5*(1+np.math.erf(v/(2**0.5)))) if False else float('nan'):.3f} \\\\"
            for lab, v in q]
    m2 = m.assign(absh=h).sort_values("absh").reset_index(drop=True)
    idx = [0, len(m2)//4, len(m2)//2, (3*len(m2))//4, len(m2)-1]
    labs = ["minimum", "25th percentile", "median", "75th percentile", "maximum"]
    rows = []
    for lab, i in zip(labs, idx):
        r = m2.iloc[i]
        rows.append(f"{lab} & {esc(r.combo_a)} vs {esc(r.combo_b)} & {r.absh:.3f} & "
                    f"{r.diff_pp:+.2f} & {r.p_holm:.3f} \\\\")
    rows.append(r"\midrule")
    rows.append(f"\\multicolumn{{3}}{{l}}{{comparisons reaching $p_{{\\mathrm{{Holm}}}} < 0.05$}} "
                f"& \\multicolumn{{2}}{{r}}{{{int(m['significant_holm_0.05'].sum())} of {len(m)}}} \\\\")
    write("t_mcnemar_summary", rows, "llccc",
          r"Rank by $|h|$ & Comparison & $|h|$ & Difference (pp) & $p_{\mathrm{Holm}}$ \\")


def t_gb1robust() -> None:
    """The GB1 arm's batch contrast at both endpoints."""
    C = pd.read_csv(T / "gb1_crossover.csv")
    rows = []
    for ep in ["0.95 x max", "top 0.1%"]:
        g = C[C["endpoint"] == ep]
        rows.append(r"\multicolumn{5}{l}{\emph{" + ep.replace("%", r"\%")
                    + (r" --- 1 target, no budget interpretable}}" if ep.startswith("0.95")
                       else r" --- 150 targets}}") + r" \\")
        for r in g.itertuples():
            flag = r"$^{\dagger}$" if r.below_floor else ("$^{*}$" if r.excludes_zero else "")
            rows.append(f"\\quad {int(r.budget)} & {r.diff_pp:+.2f}{flag} & "
                        f"{r.ci_lo:+.2f} to {r.ci_hi:+.2f} & "
                        f"{r.succ_ngain10_pct:.1f} & {r.succ_ngain100_pct:.1f} \\\\")
        rows.append(r"\addlinespace")
    rows = rows[:-1]
    write("t_gb1robust", rows, "lcccc",
          r"Budget & $\ngain$ 10 $-$ 100 & 95\% interval & "
          r"\multicolumn{2}{c}{Success (\%)} \\"
          "\n"
          r"\cmidrule(lr){4-5}"
          "\n"
          r"(assays) & (pp) & (pp) & $\ngain=10$ & $\ngain=100$ \\")


def t_varscale() -> None:
    """Factor decomposition under three scales."""
    D = pd.read_csv(T / "variance_scale_decompositions.csv")
    rows = []
    for st in ["pooled"] + list(S.DATASET_ORDER):
        g = D[D["stratum"] == st]
        lead = {m: g.loc[g[m].idxmax(), "factor"] for m in
                ("ols_raw", "ft_arcsine", "deviance")}
        rows.append(r"\multicolumn{4}{l}{\emph{" + (st if st != "pooled" else "Pooled")
                    + r"}} \\")
        for r in g.itertuples():
            star = "$^{*}$" if r.factor == lead["ols_raw"] else ""
            rows.append(f"\\quad {r.factor} & {r.ols_raw:.4f}{star} & "
                        f"{r.ft_arcsine:.4f} & {r.deviance:.4f} \\\\")
        rows.append(r"\addlinespace")
    rows = rows[:-1]
    write("t_varscale", rows, "lccc",
          r"Stratum / factor & OLS & Freeman--Tukey & Binomial \\"
          "\n"
          r" & proportion & arcsine, $n$-weighted & deviance share \\")


def t_gb1() -> None:
    """Fixed-backbone ddG at each of GB1's four mutated positions."""
    B = pd.read_csv(T / "gb1_prefilter_by_position.csv")
    rows = []
    for r in B.itertuples():
        rows.append(f"{r.wt_aa}{int(r.pos_1pga)} & {int(r.pos_proteingym)} & {int(r.n)} & "
                    f"{f2(r.min)} & {f2(r.median)} & {f2(r.max)} & {int(r.n_tolerated)} \\\\")
    write("t_gb1", rows, "lcccccc",
          r"Position & ProteinGym & Substitutions & \multicolumn{3}{c}{"
          r"$\Delta\Delta G$ (kcal\,mol$^{-1}$)} & Tolerated \\"
          "\n"
          r"\cmidrule(lr){4-6}"
          "\n"
          r"(1PGA) & numbering & tested & Min & Median & Max & at $\leq$ 0.5 \\")


def t_censcontrast() -> None:
    """Both headline contrasts under the three censoring conventions."""
    A = pd.read_csv(T / "censoring_acquisition_contrast.csv")
    B = pd.read_csv(T / "censoring_batch_contrast.csv")
    P = pd.read_csv(T / "censoring_crossover_points.csv")
    CV = ["as failure", "excluded", "as success"]
    rows = []
    for lab, F, col in (("EI $-$ greedy (pp)", A, "diff_pp"),
                        ("$\\ngain$ 10 $-$ 100 at 400 (pp)", B, "diff_pp"),
                        ("Crossover (assays)", P, "crossover_assays")):
        piv = F.pivot(index="scope", columns="convention", values=col)
        rows.append(r"\multicolumn{4}{l}{\emph{" + lab + r"}} \\")
        for sc in list(S.DATASET_ORDER) + ["pooled"]:
            nm = r"\emph{pooled}" if sc == "pooled" else sc
            fmt = f1 if col == "diff_pp" else (lambda v: "--" if pd.isna(v) else f"{v:.0f}")
            rows.append(f"\\quad {nm} & " + " & ".join(fmt(piv.loc[sc, c]) for c in CV)
                        + " \\\\")
        rows.append(r"\addlinespace")
    rows = rows[:-1]
    write("t_censcontrast", rows, "lccc",
          r"Quantity & Censored & Censored & Censored \\"
          "\n"
          r" & as failure & excluded & as success \\")


def t_shrink() -> None:
    """Bias of the span and of the between-level SD under known-equal dispersion."""
    B = pd.read_csv(T / "shrinkage_bias_by_factor.csv")
    C = pd.read_csv(T / "shrinkage_bias_contrast.csv").set_index("stratum")
    rows = []
    for st in ["pooled"] + list(S.DATASET_ORDER):
        s = B[B["stratum"] == st].set_index("factor")
        c = C.loc[st]
        lab = "Pooled" if st == "pooled" else st
        rows.append(
            f"{lab} & {f2(s.loc['representation', 'span_over_tau'])} & "
            f"{f2(s.loc['regressor', 'span_over_tau'])} & "
            f"{f1(100 * c.span_diff_rel)} & "
            f"{f1(100 * s.loc['representation', 'rel_bias_sd'])} & "
            f"{f1(100 * s.loc['regressor', 'rel_bias_sd'])} & "
            f"{f1(100 * c.sd_diff_rel)} \\\\")
    write("t_shrink", rows, "lcccccc",
          r"Stratum & \multicolumn{3}{c}{Span over levels} & "
          r"\multicolumn{3}{c}{Between-level SD} \\"
          "\n"
          r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}"
          "\n"
          r" & Repr. & Regr. & Contrast & Repr. & Regr. & Contrast \\"
          "\n"
          r" & (/$\tau$) & (/$\tau$) & (\% of $\tau$) & "
          r"bias (\%) & bias (\%) & (\% of $\tau$) \\")


def t_cost() -> None:
    d = pd.read_csv(T / "pareto_combinations.csv")
    d = d[d["pareto_cost"]].sort_values("cpu_hours_per_run")
    rows = []
    for r in d.itertuples():
        rows.append(f"{esc(r.embedding)} & {esc(S.MODEL_LABEL[r.model])} & "
                    f"{f1(100*r.success_ratio)} & {r.cpu_hours_per_run:.4f} & "
                    f"{f1(r.successes_per_cpu_hour)} \\\\")
    write("t_cost", rows, "llccc",
          r"Representation & Regressor & Success (\%) & CPU-hours per run & "
          r"Successes per CPU-hour \\")


def t_zs() -> None:
    z = pd.read_csv(T / "esm1v_zeroshot_baseline.csv").set_index("dataset")
    lp = pd.read_csv(T / "library_properties.csv").set_index("dataset")
    rows = []
    for ds in ["GFP", "RASK", "PHOT"]:
        r = z.loc[ds]
        rows.append(f"{ds} & {f3(r.spearman)} & {int(lp.loc[ds,'n_target_variants_total'])}"
                    f" & {int(r.top1pct_k):,} & {int(r.top1pct_recall_of_target)} \\\\")
    rows.append(r"YAP1 & \multicolumn{4}{c}{not computed (no cached log-probabilities)} \\")
    write("t_zs", rows, "lcccc",
          r"Library & Spearman $\rho$ & Targets & Top 1\% size & Targets in top 1\% \\")


def t_seeds() -> None:
    d = pd.read_csv(T / "robustness_seed_spread.csv")
    d = d[d["population"] == "greedy"]
    rows = []
    for r in d.itertuples():
        rows.append(f"{int(r.seed)} & {int(r.n_runs):,} & {f1(100*r.success_ratio)} & "
                    f"{f1(100*r.wilson_lo)}--{f1(100*r.wilson_hi)} \\\\")
    w = pd.read_csv(T / "robustness_kendalls_w.csv").iloc[0]
    rows.append(r"\midrule")
    rows.append(f"\\multicolumn{{4}}{{l}}{{Kendall's $W$ across {int(w.n_cells)} "
                f"$\\nstart \\times \\ngain$ cells: {f3(w.kendalls_W)}}} \\\\")
    write("t_seeds", rows, "lccc",
          r"Seed & Runs & Success (\%) & 95\% Wilson interval \\")


def t_errors() -> None:
    d = pd.read_csv(T / "qc_error_runs.csv")
    d = d[d["n_start"] <= S.PRIMARY_NSTART_MAX]
    rows = []
    for r in d.itertuples():
        rows.append(f"{r.dataset} & {esc(r.embedding)} & {esc(r.model)} & "
                    f"{int(r.n_start)} & {int(r.n_gain)} & "
                    f"{esc(str(r.final_status).replace('error:', ''))} \\\\")
    write("t_errors", rows, "lllccl",
          r"Library & Representation & Regressor & $\nstart$ & $\ngain$ & Failure \\")


def t_completecase() -> None:
    d = pd.read_csv(T / "complete_case_bound.csv")
    rows = [f"{esc(r.family)} & {int(r.n_cells_affected)} & "
            f"{int(r.smallest_affected_cell_n):,} & {int(r.max_absent_in_one_cell)} & "
            f"{f3(r.max_shift_pp)} \\\\" for r in d.itertuples()]
    write("t_completecase", rows, "lcccc",
          r"Marginal family & Cells affected & Smallest cell ($n$) & Absent & "
          r"Max shift (pp) \\")


def t_designbased() -> None:
    d = pd.read_csv(T / "design_based_inference.csv")
    rows = []
    for r in d.itertuples():
        star = "*" if r.pairs_boot_excludes_0 else ""
        pw = "$<0.0001$" if r.wild_cluster_p < 1e-4 else f3(r.wild_cluster_p)
        ps = ("$<0.0001$" if r.sign_flip_p < 1e-4
              else f"{r.sign_flip_p:.4f}" + (r"$^\dagger$" if r.sign_flip_exact else ""))
        rows.append(f"{esc(r.contrast)} & {int(r.n_clusters)} & {f2(r.mean_pp)}{star} & "
                    f"{f2(r.pairs_boot_lo)} to {f2(r.pairs_boot_hi)} & {pw} & {ps} \\\\")
    write("t_designbased", rows, "@{}p{0.30\\linewidth}ccccc@{}",
          r"Contrast & $G$ & Mean (pp) & Cluster bootstrap 95\% & Wild cluster $p$ & "
          r"Sign-flip $p$ \\")


def t_colour() -> None:
    d = pd.read_csv(T / "colour_accessibility.csv")
    rows = [f"{esc(r.figure)} & {int(r.n_colours)} & {f1(r.min_deltaE_normal)} & "
            f"{f1(r.min_deltaE_deuteranopia)} & {f1(r.min_deltaE_protanopia)} & "
            f"{r.min_luminance_gap:.3f} & {esc(r.second_channel)} \\\\"
            for r in d.itertuples()]
    write("t_colour", rows, "@{}p{0.24\\linewidth}ccccc p{0.17\\linewidth}@{}",
          r"Figure (palette) & $k$ & $\Delta E$ normal & $\Delta E$ deut. & "
          r"$\Delta E$ prot. & Lum.\ gap & Second channel \\")


def t_difficulty() -> None:
    d = pd.read_csv(T / "library_difficulty_orderings.csv")
    d = d.set_index("library").loc[[x for x in S.DATASET_ORDER if x in set(d["library"])]]
    rows = [f"{i} & {int(r.library_size):,} & {int(r.targets_post_filter)} & "
            f"{f1(r.density_per_1e5)} & {f1(r.success_greedy)} & {f1(r.success_guided)} & "
            f"{f1(r.success_random)} & {f1(r.success_all_policies)} \\\\"
            for i, r in zip(d.index, d.itertuples())]
    write("t_difficulty", rows, "lccccccc",
          r"Library & Size & Targets & Per $10^5$ & Greedy (\%) & Guided (\%) & "
          r"Random (\%) & All three (\%) \\")


def t_tuning() -> None:
    d = pd.read_csv(T / "tuning_inequality.csv")
    rows = []
    for r in d.itertuples():
        ci = ("--" if pd.isna(r.ci_lo)
              else f"{f2(r.ci_lo)} to {f2(r.ci_hi)}")
        rows.append(f"{esc(r.variant)} & {int(r.n_regressor_levels)} & "
                    f"{f2(r.sd_regressor_pp)} & {f2(r.sd_representation_pp)} & "
                    f"{f2(r.contrast_pp)} & {ci} \\\\")
    write("t_tuning", rows, "@{}p{0.30\\linewidth}ccccc@{}",
          r"Regressor factor & Levels & SD regressor (pp) & SD repr.\ (pp) & "
          r"Contrast (pp) & 95\% interval \\")


def t_noise() -> None:
    d = pd.read_csv(T / "target_noise_fragility.csv")
    rows = []
    for lib in S.DATASET_ORDER:
        g = d[d["library"] == lib]
        for j, r in enumerate(g.itertuples()):
            name = (f"{lib} ({int(r.n_targets_observed)} target"
                    f"{'s' if r.n_targets_observed != 1 else ''})" if j == 0 else "")
            rows.append(f"{name} & {r.sigma:.3f} & {f2(r.sigma_over_library_sd)} & "
                        f"{f1(r.n_targets_mean)} & "
                        f"{f1(100*r.p_all_observed_targets_retained)} & "
                        f"{f1(100*r.mean_frac_observed_targets_retained)} & "
                        f"{f1(100*r.p_argmax_unchanged)} \\\\")
        rows.append(r"\addlinespace")
    if rows and rows[-1] == r"\addlinespace":
        rows.pop()
    write("t_noise", rows, "lcccccc",
          r"Library & $\sigma$ & $\sigma/\mathrm{SD}$ & Targets (mean) & "
          r"All retained (\%) & Fraction retained (\%) & Argmax unchanged (\%) \\")


def main() -> int:
    print("supplementary table fragments:")
    for fn in (t_completecase, t_designbased, t_colour, t_difficulty, t_tuning, t_noise,
               t_libacq, t_acqregr, t_censor, t_lodo, t_ddg, t_ddgmerged, t_ddgcov, t_seedpool,
               t_startaudit, t_assays, t_acqmatched, t_spanoutcome, t_hetscale, t_ranks, t_spansd, t_families, t_endpoint, t_extension, t_xover, t_shrink, t_mcnemar_summary, t_gb1robust, t_censcontrast, t_gb1, t_varscale, t_cost, t_zs, t_seeds,
               t_errors):
        fn()
    return 0


if __name__ == "__main__":
    sys.exit(main())
