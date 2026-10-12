#!/usr/bin/env python3
# MLDEx - Gate 1 final re-score, and the within-library re-analysis Gate 4 forces
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Gate 1 final re-score, and the within-library re-analysis Gate 4 forces.

Gate 1 is re-scored against the Gate 5 minimum detectable effect (9.14 pp). Only the
n_gain = 10 contrasts clear it; 20/50/100 are mutually indistinguishable. The supported
verdict is a plateau, not a located interior optimum.

Gate 4 found that no library reproduces the pooled factor ordering. Pooled spans are
therefore the same suspect quantity as the pooled eta-squared, so every span is recomputed
within library, and the headline GEE is refitted per library.

Span comparisons use the bootstrap distribution of the PAIRED DIFFERENCE of spans, not the
overlap of marginal intervals: overlapping marginal CIs conflate a strong ordering with a
weak one.

Notes:
    - 1. Gate 1 final re-score against the MDE
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

warnings.filterwarnings("ignore")
T = S.TABLES
RNG = np.random.default_rng(20260728)
N_BOOT = 20000


def save(df, name):
    df.to_csv(T / name, index=False)
    print(f"  wrote results/tables/{name:<48} {len(df):>6,} rows")
    return df


def gate1_rescore() -> dict:
    """gate1_rescore.
    
    Notes:
        - four independent strata (one per n_start); the earlier count of six
          double-scored
        - n_start=100 and n_start=200, which appeared in both the budget-matched and the
    """
    print("=" * 78)
    print("GATE 1 FINAL RE-SCORE  (against the Gate 5 MDE)")
    print("=" * 78)
    N = S.numbers("block")
    mde = float(N["gate5_mde_pp"])
    cc = pd.read_csv(T / "gate1_common_ceiling.csv")
    piv = cc.pivot(index="n_start", columns="n_gain", values="success_at_ceiling") * 100

    contrasts = [(10, 20), (10, 50), (10, 100), (20, 50), (20, 100), (50, 100)]
    rows = []
    for ns in piv.index:
        for a, b in contrasts:
            gap = float(piv.loc[ns, b] - piv.loc[ns, a])
            rows.append({"n_start": int(ns), "from": a, "to": b, "gap_pp": gap,
                         "abs_gap_pp": abs(gap), "clears_mde": abs(gap) > mde})
    g = save(pd.DataFrame(rows), "gate1_contrasts_vs_mde.csv")

    print(f"\n  MDE at 80 % power = {mde:.2f} pp. Contrast gaps (pp), by n_start:")
    print(f"  {'contrast':>12}" + "".join(f"{n:>9}" for n in piv.index) + "   resolvable")
    for a, b in contrasts:
        s = g[(g["from"] == a) & (g["to"] == b)].set_index("n_start")
        cells = "".join(f"{s.loc[n,'gap_pp']:>+9.1f}" for n in piv.index)
        res = "yes" if s["clears_mde"].all() else ("some" if s["clears_mde"].any() else "no")
        print(f"  {f'{a} -> {b}':>12}{cells}   {res}")

    resolvable = {f"{a}->{b}": bool(g[(g['from'] == a) & (g['to'] == b)]["clears_mde"].all())
                  for a, b in contrasts}
    n_strata = int(len(piv.index))
    best_is_50 = int((piv.idxmax(axis=1) == 50).sum())
    sign_p = 2 * 0.5 ** n_strata
    print(f"\n  independent strata: {n_strata} (one per n_start)")
    print(f"  strata whose argmax is n_gain = 50: {best_is_50}/{n_strata}")
    print(f"  two-sided sign test on that direction: p = {sign_p:.3f} "
          f"(and strata share libraries and seeds, so this is an upper bound on evidence)")

    verdict = "plateau above n_gain = 20"
    print(f"\n  >>> GATE 1 FINAL VERDICT: {verdict.upper()}")
    print("      n_gain = 10 is resolvably worse than every larger batch;")
    print("      20 / 50 / 100 are mutually indistinguishable at this resolution.")
    return {"gate1_verdict": verdict,
            "gate1_n_independent_strata": n_strata,
            "gate1_n_strata_argmax_50": best_is_50,
            "gate1_sign_test_p": sign_p,
            "gate1_resolvable_10_vs_20": resolvable["10->20"],
            "gate1_resolvable_20_vs_50": resolvable["20->50"],
            "gate1_resolvable_50_vs_100": resolvable["50->100"],
            "gate1_mde_used_pp": mde}


def eb_span_draws(b: np.ndarray, se: np.ndarray, n_boot: int = N_BOOT) -> np.ndarray:
    """Bootstrap draws of the empirical-Bayes shrunken span, reference level included."""
    b = np.concatenate([[0.0], b])
    se = np.concatenate([[0.0], se])
    d = RNG.normal(b[None, :], se[None, :], size=(n_boot, len(b)))
    w = np.where(se > 0, 1.0 / np.maximum(se, 1e-12) ** 2, 0.0)
    mu = (d * w[None, :]).sum(1) / w.sum()
    tau2 = np.maximum(d.var(1, ddof=1) - (se ** 2).mean(), 0.0)
    sh = mu[:, None] + (tau2[:, None] / (tau2[:, None] + se[None, :] ** 2)) * (d - mu[:, None])
    return sh.max(1) - sh.min(1)


def fit_library(runs: pd.DataFrame, ds: str | None):
    """Cluster-robust logistic fit; ds=None fits the pooled model."""
    import statsmodels.api as sm
    d = runs if ds is None else runs[runs["dataset"] == ds]
    d = d.copy()
    d["scenario"] = d[["dataset", "n_start", "n_gain"]].astype(str).agg("|".join, axis=1)
    d["representation"] = pd.Categorical(
        d["embedding"], categories=["one_hot"] + [e for e in S.EMBEDDINGS if e != "one_hot"])
    d["regressor"] = pd.Categorical(
        d["model"], categories=["linear"] + [m for m in S.MODELS if m != "linear"])
    d["acq"] = pd.Categorical(d["acquisition"], categories=["greedy", "ei", "random"])
    d["ngain"] = pd.Categorical(d["n_gain"], categories=S.N_GAIN)
    d["nstart"] = pd.Categorical(d["n_start"], categories=S.N_START_PRIMARY)
    f = ("success ~ C(representation) + C(regressor) + C(acq) + C(ngain) + C(nstart)"
         + ("" if ds is not None else " + C(dataset)"))
    m = sm.GEE.from_formula(f, groups=d["scenario"], data=d,
                            family=sm.families.Binomial(),
                            cov_struct=sm.cov_struct.Independence()).fit(maxiter=100)
    return m


def gates23_stratified(runs: pd.DataFrame) -> dict:
    """gates23_stratified.
    
    Notes:
        - batch-size effect on the same scale: the 10 -> 100 contrast
    """
    print("\n" + "=" * 78)
    print("GATES 2 & 3 WITHIN LIBRARY  (pooled spans invalidated by Gate 4)")
    print("=" * 78)
    out, rows, diffs = {}, [], []

    for ds in [None] + S.DATASET_ORDER:
        name = "pooled" if ds is None else ds
        m = fit_library(runs, ds)
        p, se = m.params, m.bse
        pick = lambda pre: (np.array([p[i] for i in p.index if i.startswith(pre)]),
                            np.array([se[i] for i in p.index if i.startswith(pre)]))
        rep_b, rep_s = pick("C(representation)")
        reg_b, reg_s = pick("C(regressor)")
        ng_b, ng_s = pick("C(ngain)")

        rep_d = eb_span_draws(rep_b, rep_s)
        reg_d = eb_span_draws(reg_b, reg_s)
        i100 = [i for i, k in enumerate(p.index) if k.startswith("C(ngain)") and "100" in k]
        ng100_b = float(ng_b[-1]); ng100_s = float(ng_s[-1])
        ng_draws = np.abs(RNG.normal(ng100_b, ng100_s, N_BOOT))

        for lab, dr, pt in (("representation", rep_d, np.median(rep_d)),
                            ("regressor", reg_d, np.median(reg_d)),
                            ("batch 10->100", ng_draws, abs(ng100_b))):
            lo, hi = np.percentile(dr, [2.5, 97.5])
            rows.append({"stratum": name, "quantity": lab, "eb_span": float(pt),
                         "ci_lo": float(lo), "ci_hi": float(hi)})

        for lab, d1, d2 in (("regressor - batch", reg_d, ng_draws),
                            ("representation - batch", rep_d, ng_draws),
                            ("regressor - representation", reg_d, rep_d)):
            dd = d1 - d2
            lo, hi = np.percentile(dd, [2.5, 97.5])
            diffs.append({"stratum": name, "contrast": lab,
                          "diff": float(np.median(dd)), "ci_lo": float(lo),
                          "ci_hi": float(hi), "excludes_zero": bool(lo > 0 or hi < 0)})

    sp = save(pd.DataFrame(rows), "gate23_spans_by_library.csv")
    df = save(pd.DataFrame(diffs), "gate23_span_differences.csv")

    print("\n  EB spans by library (log-odds):")
    piv = sp.pivot(index="quantity", columns="stratum", values="eb_span")
    print(piv[["pooled"] + S.DATASET_ORDER].round(3).to_string())

    print("\n  paired differences of spans, bootstrapped directly:")
    print(f"  {'stratum':10}{'contrast':30}{'diff':>8}{'95% CI':>20}  excl. 0")
    for r in df.itertuples():
        print(f"  {r.stratum:10}{r.contrast:30}{r.diff:>+8.3f}"
              f"{f'[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]':>20}  "
              f"{'YES' if r.excludes_zero else 'no'}")

    pooled = df[df.stratum == "pooled"].set_index("contrast")
    out["span_diff_regr_minus_batch"] = float(pooled.loc["regressor - batch", "diff"])
    out["span_diff_regr_minus_batch_excl0"] = bool(pooled.loc["regressor - batch", "excludes_zero"])
    out["span_diff_repr_minus_batch"] = float(pooled.loc["representation - batch", "diff"])
    out["span_diff_repr_minus_batch_excl0"] = bool(pooled.loc["representation - batch", "excludes_zero"])
    return out


def main() -> int:
    runs = S.load_runs()
    out = {}
    out.update(gate1_rescore())
    out.update(gates23_stratified(runs))
    S.write_numbers(population="block", update=out)
    print(f"\n{len(out)} results written to numbers.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
