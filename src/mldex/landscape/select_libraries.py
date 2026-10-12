# MLDEx - Library selection for the Story-B expansion
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Library selection for the Story-B expansion.

The expansion needs libraries chosen so that the candidate explanations for "which
configuration decision dominates" can be told apart. In the four-library corpus they cannot:
target density, library size and budget fraction all scale as the inverse of library size at
roughly fixed target count, so a covariate model on them is unidentifiable at any sample
size. Adding twelve arbitrary libraries does not fix that -- it produces twelve more points
on the same line. The set has to be chosen against the collinearity.

This selects a subset of size k from a candidate pool by minimising the WORST absolute
pairwise Spearman correlation among the nominated covariates, which is the quantity that
decides whether a covariate model is identifiable, rather than the mean, which a few
well-separated pairs can flatter. Exhaustive search is used when the pool is small enough and
a seeded exchange heuristic otherwise; both report the achieved worst-|rho|, so the selection
can be judged rather than trusted.

Hard constraints are applied before the search, not traded off inside it: a minimum count of
combinatorial libraries, a minimum count per assay type, and any libraries pinned in by hand
(the four already run, so the expansion extends the corpus instead of replacing it).

This script does NOT need a cluster and does NOT run campaigns. It needs one row of computed
covariates per candidate library, which is what landscape_covariates.py produces from a DMS
table.

Notes:
    - Choose a library subset that decorrelates the candidate landscape drivers.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_COVARIATES = ["size", "density_per_1e5", "epistasis_rank", "local_optima_per_1e5",
                      "navigability", "seed_to_target_median"]


def worst_abs_corr(df: pd.DataFrame, cols: list[str]) -> float:
    """Largest absolute pairwise Spearman correlation among `cols`. NaN-safe."""
    sub = df[cols].dropna(axis=1, how="all")
    if sub.shape[1] < 2 or len(sub) < 3:
        return np.nan
    c = sub.corr(method="spearman").to_numpy()
    iu = np.triu_indices_from(c, k=1)
    v = np.abs(c[iu])
    v = v[np.isfinite(v)]
    return float(v.max()) if len(v) else np.nan


def _feasible(sub: pd.DataFrame, min_combinatorial: int, min_per_assay: int) -> bool:
    if "is_combinatorial" in sub and int(sub["is_combinatorial"].sum()) < min_combinatorial:
        return False
    if "assay_type" in sub and min_per_assay > 0:
        counts = sub["assay_type"].value_counts()
        if len(counts) < 2 or int(counts.min()) < min_per_assay:
            return False
    return True


def select(pool: pd.DataFrame, k: int, covariates: list[str], pinned: list[str],
           min_combinatorial: int = 0, min_per_assay: int = 0,
           n_restarts: int = 200, seed: int = 0) -> tuple[list[str], float]:
    """Return (chosen library names, achieved worst |rho|)."""
    rng = np.random.default_rng(seed)
    names = list(pool["library"])
    pinned = [p for p in pinned if p in names]
    free = [n for n in names if n not in pinned]
    need = k - len(pinned)
    if need < 0:
        raise SystemExit(f"{len(pinned)} pinned libraries exceeds k={k}")
    if need > len(free):
        raise SystemExit(f"pool has {len(free)} free candidates, need {need}")

    idx = pool.set_index("library")

    def score(sel: list[str]) -> float:
        sub = idx.loc[sel]
        if not _feasible(sub, min_combinatorial, min_per_assay):
            return np.inf
        w = worst_abs_corr(sub, covariates)
        return np.inf if not np.isfinite(w) else w

    n_comb = len(list(itertools.combinations(range(len(free)), need))) if need <= 12 else None
    if n_comb is not None and n_comb <= 200_000:
        best, best_s = None, np.inf
        for c in itertools.combinations(free, need):
            s = score(pinned + list(c))
            if s < best_s:
                best, best_s = pinned + list(c), s
        return best, best_s

    best, best_s = None, np.inf
    for _ in range(n_restarts):
        cur = pinned + list(rng.choice(free, need, replace=False))
        cur_s = score(cur)
        improved = True
        while improved:
            improved = False
            for i in range(len(pinned), len(cur)):
                for cand in free:
                    if cand in cur:
                        continue
                    trial = list(cur)
                    trial[i] = cand
                    s = score(trial)
                    if s < cur_s - 1e-12:
                        cur, cur_s, improved = trial, s, True
        if cur_s < best_s:
            best, best_s = cur, cur_s
    return best, best_s


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--covariate-table",
                    default="results/tables/landscape_covariates.csv")
    ap.add_argument("-k", type=int, default=16)
    ap.add_argument("--covariates", nargs="*", default=None,
                    help="default: selection.covariates from config/libraries.yaml")
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[3]
                                            / "config" / "libraries.yaml"))
    ap.add_argument("--pin", nargs="*", default=["GFP", "PHOT", "RASK", "YAP1"],
                    help="libraries that must be retained (the corpus already run)")
    ap.add_argument("--min-combinatorial", type=int, default=8)
    ap.add_argument("--min-per-assay", type=int, default=2)
    ap.add_argument("--out", default="results/tables/selected_libraries.csv")
    args = ap.parse_args()

    pool = pd.read_csv(args.covariate_table)
    # The covariate set is fixed in config, not defaulted here. Running with a different set
    # silently reports a different worst-|rho| than the one the pre-registration records --
    # the module default returns 0.885 where the fixed set returns 0.567, because the default
    # still carries density (constant under the primary endpoint) and navigability
    # (rho -0.89 with local optima). One source of truth, or the number means nothing.
    cov_req = args.covariates
    if cov_req is None:
        cfg = Path(args.config)
        if cfg.exists():
            import yaml
            sel = (yaml.safe_load(cfg.read_text()) or {}).get("selection", {})
            cov_req = sel.get("covariates") or DEFAULT_COVARIATES
            print(f"covariates from {cfg.name}: {cov_req}")
        else:
            cov_req = DEFAULT_COVARIATES
            print(f"no config at {cfg}; falling back to module defaults")
    cov = [c for c in cov_req if c in pool.columns]
    print(f"pool: {len(pool)} candidate libraries; covariates: {cov}")
    print(f"worst |rho| over the WHOLE pool: {worst_abs_corr(pool, cov):.3f}")

    if len(pool) < args.k:
        print(f"\nCANNOT SELECT: pool has {len(pool)} libraries, k={args.k}.")
        print("Compute covariates for the candidate pool first "
              "(analysis/landscape_covariates.py needs each library's DMS table).")
        return 2

    chosen, achieved = select(pool, args.k, cov, args.pin,
                              args.min_combinatorial, args.min_per_assay)
    print(f"\nselected {len(chosen)}: {', '.join(sorted(chosen))}")
    print(f"achieved worst |rho| among {cov}: {achieved:.3f}")
    out = pool[pool["library"].isin(chosen)].copy()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(out.set_index("library")[cov].round(3).to_string())
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
