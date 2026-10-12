#!/usr/bin/env python3
# MLDEx - B.4.1 / B.4.2 --- one resolution bound per comparison family, multiplicity included
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""B.4.1 / B.4.2 --- one resolution bound per comparison family, multiplicity included.

The manuscript quotes a single resolution of 9.14 percentage points and screens every
comparison against it. That figure is the median cluster-bootstrap standard error of a
paired difference among the top-fifteen COMBINATIONS, converted at alpha = 0.05 and 80%
power. It is the right bound for that family and the wrong one for every other, because a
family's resolution depends on how many clusters its contrasts are paired over and on how
many contrasts are being screened at once.

Two corrections are applied here.

  Per family. Each family's bound is computed from its own pairing unit: the top-fifteen
  combinations pair over 192 scenarios, the within-library batch contrasts over 12
  (n_start x seed) cells, the per-library combination contrasts over 48, and the random arm
  carries one independent outcome per scenario rather than per run.

  Multiplicity. The top-fifteen family screens 105 pairwise comparisons. Holm's procedure
  compares the smallest p-value against alpha / 105, so the effective two-sided critical
  value for the comparison that has to clear the bound first is much larger than 1.96, and
  the detectable difference grows in proportion. A bound that ignores this understates by
  the ratio of the two critical values.

Both are reported, with the unadjusted single-comparison value retained so the change is
visible. The bound is also converted to Cohen's h at the observed base rate, because the
McNemar results are reported on that scale and the two must be screened consistently.

No new simulation. Reads the existing bootstrap standard errors.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

warnings.filterwarnings("ignore")
T = S.TABLES
ALPHA, POWER = 0.05, 0.80


def mde(se_pp: float, alpha: float, power: float = POWER, dfree: int | None = None) -> float:
    """Minimum detectable paired difference, normal or t reference."""
    if dfree is None:
        return (sps.norm.ppf(1 - alpha / 2) + sps.norm.ppf(power)) * se_pp
    return (sps.t.ppf(1 - alpha / 2, dfree) + sps.t.ppf(power, dfree)) * se_pp


def cohens_h(p1: float, d_pp: float) -> float:
    p2 = min(max(p1 + d_pp / 100.0, 0.0), 1.0)
    return float(2 * np.arcsin(np.sqrt(p2)) - 2 * np.arcsin(np.sqrt(p1)))


def main() -> None:
    """main.
    
    Notes:
        - ---- family 1: the top-fifteen combinations (the family that sets the
          headline) ----
        - Holm's threshold for the smallest p
        - Figure 4b displays contrasts computed with the libraries pooled, so neither
          the
        - per-library bounds above nor the top-fifteen figure applies to it. Its pairing
          unit
        - is the (n_start x seed) cell with libraries averaged inside, which is 12
          clusters,
        - and its family is the 6 pairwise batch comparisons at each of 4 initial-set
          sizes.
        - ---- family 3: the random arm, priced at its cluster count
          -----------------------
    """
    rows, macros = [], {}
    b = S.numbers("block")

    tt = pd.read_csv(T / "gate5_tost_top15.csv")
    se15 = float(tt["se_pp"].median())
    n_pairs = int(len(tt))
    a_holm = ALPHA / n_pairs
    m_unadj = mde(se15, ALPHA)
    m_holm = mde(se15, a_holm)
    base = float(b["best_combo_success"])
    rows.append({"family": "top-15 combinations", "n_comparisons": n_pairs,
                 "pairing_unit": "scenario", "n_clusters": int(b["gate5_n_clusters"]),
                 "median_se_pp": se15, "alpha": ALPHA, "mde_pp": m_unadj,
                 "alpha_adjusted": a_holm, "mde_adjusted_pp": m_holm,
                 "inflation": m_holm / m_unadj,
                 "h_at_mde": cohens_h(base, m_unadj),
                 "h_at_mde_adjusted": cohens_h(base, m_holm)})

    q = pd.read_csv(T / "batch_resolution_by_library.csv")
    for ds, g in q.groupby("dataset"):
        se = float(g["se_cr2_pp"].median())
        npair = int(len(g))
        rows.append({"family": f"batch contrasts, {ds}", "n_comparisons": npair,
                     "pairing_unit": "n_start x seed", "n_clusters": int(g["n_clusters"].iloc[0]),
                     "median_se_pp": se, "alpha": ALPHA,
                     "mde_pp": mde(se, ALPHA, dfree=int(g["n_clusters"].iloc[0]) - 1),
                     "alpha_adjusted": ALPHA / npair,
                     "mde_adjusted_pp": mde(se, ALPHA / npair,
                                            dfree=int(g["n_clusters"].iloc[0]) - 1),
                     "inflation": np.nan, "h_at_mde": np.nan,
                     "h_at_mde_adjusted": np.nan})

    r = S.load_runs()
    r = r[r["n_start"] <= S.PRIMARY_NSTART_MAX].copy()
    c = pd.read_parquet(S.ROOT / "results" / "derived" / "cycles.parquet",
                        columns=["run_id", "cycle", "best_known_after"])
    m = c.merge(r[["run_id", "target"]], on="run_id", how="inner")
    hit = (m[m["best_known_after"] >= m["target"]]
           .groupby("run_id")["cycle"].min().rename("hit_cycle"))
    r = r.merge(hit, on="run_id", how="left")
    r["win"] = ((r["n_gain"] * r["hit_cycle"]) <= 400).fillna(False).astype(float)
    rng = np.random.default_rng(20260803)
    levels = sorted(r["n_gain"].unique())
    ses = []
    for i in range(len(levels)):
        for j in range(i + 1, len(levels)):
            a = r[r["n_gain"] == levels[i]].groupby(["n_start", "seed"])["win"].mean()
            bq = r[r["n_gain"] == levels[j]].groupby(["n_start", "seed"])["win"].mean()
            dd = 100 * (a - bq).dropna().to_numpy()
            ses.append(float(dd.std(ddof=1) / np.sqrt(len(dd))))
    G = len(dd)
    se_pool = float(np.median(ses))
    n_cmp = len(ses) * r["n_start"].nunique()
    rows.append({"family": "batch contrasts, pooled", "n_comparisons": n_cmp,
                 "pairing_unit": "n_start x seed", "n_clusters": G,
                 "median_se_pp": se_pool, "alpha": ALPHA,
                 "mde_pp": mde(se_pool, ALPHA, dfree=G - 1),
                 "alpha_adjusted": ALPHA / n_cmp,
                 "mde_adjusted_pp": mde(se_pool, ALPHA / n_cmp, dfree=G - 1),
                 "inflation": np.nan, "h_at_mde": np.nan, "h_at_mde_adjusted": np.nan})

    sep = pd.read_csv(T / "si_separation_by_acquisition.csv").set_index("acquisition")
    n_eff = int(sep.loc["random", "n_clusters"])
    p_rand = float(b["success_random"])
    se_rand = 100 * np.sqrt(p_rand * (1 - p_rand) / n_eff)
    rows.append({"family": "random arm", "n_comparisons": 1, "pairing_unit": "scenario",
                 "n_clusters": n_eff, "median_se_pp": se_rand, "alpha": ALPHA,
                 "mde_pp": mde(se_rand, ALPHA), "alpha_adjusted": ALPHA,
                 "mde_adjusted_pp": mde(se_rand, ALPHA), "inflation": 1.0,
                 "h_at_mde": np.nan, "h_at_mde_adjusted": np.nan})

    F = pd.DataFrame(rows)
    F.to_csv(T / "resolution_by_family.csv", index=False)

    print("resolution bound by comparison family")
    for r in F.itertuples():
        adj = (f"  Holm({r.n_comparisons}) -> {r.mde_adjusted_pp:6.2f} pp"
               if r.n_comparisons > 1 else "")
        print(f"  {r.family:26s} clusters={int(r.n_clusters):4d}  SE={r.median_se_pp:5.2f} pp"
              f"  MDE={r.mde_pp:6.2f} pp{adj}")

    macros = {
        "mde_top15_unadjusted_pp": round(m_unadj, 2),
        "mde_top15_holm_pp": round(m_holm, 2),
        "mde_top15_inflation": round(m_holm / m_unadj, 2),
        "mde_top15_alpha_holm": f"{a_holm:.1e}",
        "mde_top15_n_pairs": n_pairs,
        "mde_top15_se_pp": round(se15, 2),
        "mde_h_unadjusted": round(cohens_h(base, m_unadj), 2),
        "mde_h_holm": round(cohens_h(base, m_holm), 2),
        "mde_batch_pooled_pp": round(mde(se_pool, ALPHA, dfree=G - 1), 2),
        "mde_batch_pooled_holm_pp": round(mde(se_pool, ALPHA / n_cmp, dfree=G - 1), 2),
        "mde_batch_pooled_clusters": G,
        "mde_batch_pooled_ncmp": n_cmp,
        "mde_random_pp": round(mde(se_rand, ALPHA), 2),
        "mde_random_clusters": n_eff,
        "mde_alpha": ALPHA, "mde_power": POWER,
    }
    (T / "resolution_by_family.json").write_text(json.dumps(macros, indent=2, sort_keys=True))
    print(f"\n  Holm-adjusted alpha for the smallest p: {a_holm:.2e}")
    print(f"  detectable difference {m_unadj:.2f} -> {m_holm:.2f} pp "
          f"({m_holm / m_unadj:.2f}x), i.e. Cohen's h "
          f"{cohens_h(base, m_unadj):.2f} -> {cohens_h(base, m_holm):.2f}")
    print(f"\nwrote resolution_by_family.csv + .json ({len(macros)} values)")


if __name__ == "__main__":
    main()
