#!/usr/bin/env python3
# MLDEx - C8. What does multiplicity look like across the whole study, not one family at a time?
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""C8. What does multiplicity look like across the whole study, not one family at a time?

This work screens each comparison family against its own bound, which is the right unit for
deciding whether a particular difference is resolvable: a family's resolution depends on how
many clusters its contrasts are paired over and how many are screened together, and those
differ by more than an order of magnitude between families here. But per-family control says
nothing about the study as a whole. A reader is entitled to ask how many tests were run in
total and what the chance is that at least one apparently-resolved difference is spurious.

The answer is reported rather than argued, and it is reported for the honest denominator:
every comparison this study screens, not only the ones it reports as significant. Three
figures are given.

  total comparisons     summed over every declared family.
  study-wide FWER       the probability of at least one false rejection across all of them
                        if each were tested at its own nominal alpha and all null.
  Bonferroni floor      the alpha a single test would need for study-wide control at 0.05,
                        and what that does to the largest family's resolvable difference.

The third turns out to be nearly free, which was not the expectation. The leading family
already screens 105 comparisons under Holm, so its adjusted alpha is within a factor of two
of the study-wide Bonferroni alpha, and moving to study-wide control widens its resolvable
difference by about one percent. Per-family bounds are therefore reported for interpretation
-- they say what each comparison can resolve -- while the study-wide figures below establish
that no conclusion depends on that choice.

No new simulation. Reads results/tables/resolution_by_family.csv.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

T = S.TABLES


def main() -> None:
    """main.
    
    Notes:
        - the pooled batch family is the union of the four per-library ones; counting
          both would
        - if every comparison were null and tested at its own family-adjusted alpha
        - does any reported verdict change? the only significant screened result in the
          study is
        - the absence of one among the top-15, so the check is whether that absence
          survives
    """
    F = pd.read_csv(T / "resolution_by_family.csv")
    fam = F[F["family"] != "batch contrasts, pooled"].copy()
    n_tot = int(fam["n_comparisons"].sum())
    n_fam = int(len(fam))
    print(f"C8 study-wide multiplicity over {n_fam} families, {n_tot} comparisons")
    for r in fam.itertuples():
        print(f"  {r.family:26s} {int(r.n_comparisons):4d} comparisons  "
              f"bound {r.mde_adjusted_pp:6.2f} pp")

    p_any = 1 - float(np.prod([(1 - r.alpha_adjusted) ** r.n_comparisons
                               for r in fam.itertuples()]))
    p_naive = 1 - 0.95 ** n_tot
    bonf = 0.05 / n_tot

    top = F[F["family"] == "top-15 combinations"].iloc[0]
    se = float(top["median_se_pp"])
    z_now = sps.norm.ppf(1 - float(top["alpha_adjusted"]) / 2) + sps.norm.ppf(0.8)
    z_bonf = sps.norm.ppf(1 - bonf / 2) + sps.norm.ppf(0.8)
    mde_now = z_now * se
    mde_bonf = z_bonf * se

    print(f"\n  study-wide FWER, per-family adjusted : {100 * p_any:.2f}%")
    print(f"  study-wide FWER, no adjustment at all: {100 * p_naive:.1f}%")
    print(f"  Bonferroni alpha for 0.05 study-wide : {bonf:.2e}")
    print(f"  leading family's bound now           : {mde_now:.1f} pp")
    print(f"  leading family's bound if study-wide : {mde_bonf:.1f} pp "
          f"({mde_bonf / mde_now:.2f}x)")

    print("\n  per-family bound, own alpha vs study-wide Bonferroni:")
    rows = []
    for r in fam.itertuples():
        z_f = sps.norm.ppf(1 - float(r.alpha_adjusted) / 2) + sps.norm.ppf(0.8)
        z_s = sps.norm.ppf(1 - bonf / 2) + sps.norm.ppf(0.8)
        m_f, m_s = z_f * float(r.median_se_pp), z_s * float(r.median_se_pp)
        rows.append({"family": r.family, "n_comparisons": int(r.n_comparisons),
                     "mde_own_pp": m_f, "mde_studywide_pp": m_s,
                     "inflation": m_s / m_f})
        print(f"    {r.family:26s} {m_f:7.2f} -> {m_s:7.2f} pp  ({m_s / m_f:.2f}x)")
    P = pd.DataFrame(rows)
    P.to_csv(T / "study_multiplicity_by_family.csv", index=False)

    mc = pd.read_csv(T / "mcnemar_top15_greedy.csv")
    still_ns = int((mc["p_value"] >= bonf).sum())
    print(f"\n  top-15 comparisons non-significant at the study-wide alpha: "
          f"{still_ns}/{len(mc)}")

    out = {"n_families": n_fam, "n_comparisons": n_tot,
           "max_inflation": round(float(P["inflation"].max()), 2),
           "top15_ns_at_studywide": still_ns, "top15_n": int(len(mc)),
           "fwer_family_adjusted_pct": round(100 * p_any, 2),
           "fwer_unadjusted_pct": round(100 * p_naive, 1),
           "bonferroni_alpha": bonf,
           "mde_leading_family_pp": round(mde_now, 1),
           "mde_leading_family_studywide_pp": round(mde_bonf, 1),
           "inflation": round(mde_bonf / mde_now, 2)}
    (T / "study_multiplicity.json").write_text(json.dumps(out, indent=2, sort_keys=True))
    print(f"\nwrote study_multiplicity.json ({len(out)} values)")


if __name__ == "__main__":
    main()
