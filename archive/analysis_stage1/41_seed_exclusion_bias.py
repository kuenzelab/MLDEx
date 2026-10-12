#!/usr/bin/env python3
# MLDEx - C5. Which way does excluding at-target variants from the seed pool bias a contrast?
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""C5. Which way does excluding at-target variants from the seed pool bias a contrast?

The Methods state that this exclusion "depresses measured success uniformly across arms and
compresses all of them toward the floor", and conclude that the resulting bias is
"conservative for between-arm contrasts". The first half is right. The conclusion does not
follow from it, and the algebra runs the other way.

Decompose a run's success. It succeeds either because its starting set already contains a
variant at or above threshold -- which ends the run before any model is fitted -- or because
the campaign finds one. Writing q for the probability that an n_start draw contains a target
and s for the arm's conditional success given that it does not,

    p_arm = q + (1 - q) * s_arm

and q depends only on (library, n_start, seed): the seed draw is made before the arm is
chosen and is identical across acquisition policies, batch sizes, representations and
regressors within a scenario. Therefore

    p_A - p_B = (1 - q) * (s_A - s_B)

Any q > 0 multiplies a between-arm contrast by (1 - q) < 1 -- it ATTENUATES it. Excluding
targets from the seed pool sets q = 0, which removes that attenuation and yields the largest
contrast the design can produce. The exclusion is therefore anticonservative for between-arm
differences, not conservative, and the direction stated in the Methods is inverted.

What IS conservative is the effect on absolute success rates, which the exclusion depresses,
and the manuscript already declines to interpret those. So the practical consequence is
confined to one sentence being wrong rather than to a result being wrong -- but the sentence
is load-bearing, because it is the justification offered for not having run the capped-start
arm.

This script computes the q that was avoided, exactly, so the size of the avoided attenuation
is on the record rather than asserted. q is hypergeometric: a draw of n_start without
replacement from the seed pool, which contains some number of at-target variants.

No new simulation. Reads the seed-pool composition and library properties.

Notes:
    - the seeding rule draws from the most stable 30%
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

warnings.filterwarnings("ignore")
T = S.TABLES
N_START = [100, 200, 500, 1000]
POOL_FRAC = 0.30


def main() -> None:
    """main.
    
    Notes:
        - Upper bound on q: assume every target survives into the seed pool. The pool is
          the
        - most-stable 30%, and stability is near-orthogonal to fitness on these
          libraries, so
        - a target's chance of being in it is close to the pool fraction; taking all of
          them
        - gives the largest attenuation the exclusion could have been avoiding, which is
          the
    """
    lp = pd.read_csv(T / "library_properties.csv").set_index("dataset")
    print("C5: attenuation avoided by excluding at-target variants from the seed pool")
    print("    q = P(an n_start draw would contain a target); contrast scales by (1 - q)\n")

    rows = []
    for ds in S.DATASET_ORDER:
        r = lp.loc[ds]
        n_lib = int(r["n_variants_filtered"])
        n_tar = int(r["n_target_variants_total"] - r["n_target_variants_removed_by_filter"])
        pool = max(int(POOL_FRAC * n_lib), 1)
        t_pool = min(n_tar, pool)
        for ns in N_START:
            q = float(1 - hypergeom.pmf(0, pool, t_pool, min(ns, pool)))
            rows.append({"dataset": ds, "n_start": ns, "pool_size": pool,
                         "targets_in_pool": t_pool, "q": q, "attenuation": 1 - q})
            print(f"  {ds:5s} n_start={ns:5d}  targets in pool {t_pool:3d}  "
                  f"q = {100*q:6.2f}%   contrast x {1-q:.3f}")
    D = pd.DataFrame(rows)
    D.to_csv(T / "seed_exclusion_attenuation.csv", index=False)

    worst = D.loc[D["q"].idxmax()]
    print(f"\n  largest avoided attenuation: {worst['dataset']} at "
          f"n_start = {int(worst['n_start'])}, q = {100*worst['q']:.1f}% "
          f"(contrast would be multiplied by {worst['attenuation']:.3f})")
    print(f"  median across the {len(D)} (library, n_start) cells: "
          f"q = {100*D['q'].median():.2f}%")

    out = {"q_max_pct": round(100 * float(D["q"].max()), 1),
           "q_max_dataset": str(worst["dataset"]),
           "q_max_nstart": int(worst["n_start"]),
           "attenuation_min": round(float(D["attenuation"].min()), 3),
           "q_median_pct": round(100 * float(D["q"].median()), 2),
           "n_cells": int(len(D)),
           "direction": "exclusion removes attenuation, so it is ANTIconservative for "
                        "between-arm contrasts and conservative for absolute rates"}
    (T / "seed_exclusion_bias.json").write_text(json.dumps(out, indent=2, sort_keys=True))
    print(f"\nwrote 1 table + seed_exclusion_bias.json")


if __name__ == "__main__":
    main()
