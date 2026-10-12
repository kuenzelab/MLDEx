# MLDEx - Landscape covariates for the Story-B decorrelation gate
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Landscape covariates for the Story-B decorrelation gate.

Every quantity here is computed from a DMS table and nothing else: no structure, no model,
no cluster. That is deliberate. The Story-B ceiling claim is that a property of the
landscape, *measurable before a campaign is run*, predicts which configuration decision
dominates. A covariate that needed a campaign to measure would make the claim circular, and
one that needed a structure would restrict the claim to libraries with one.

Definitions, and why each is the version implemented:

*Neighbour relation.* Two variants are neighbours when their mutation sets differ at exactly
one position, counting wild type as the absent state. This is Hamming-1 in the mutated
sequence, which is the move a single round of site-saturation actually makes. It is computed
by the wildcard-key trick -- for each variant and each of its mutated positions, emit the
variant with that position deleted; variants sharing a wildcard key differ only there -- so
the cost is O(n x mutations) rather than O(n^2). A pairwise scan over PHOT's 167,511
variants is 1.4e10 comparisons and is not run.

*Epistasis.* Departure of the multi-mutants from an additive model over their constituent
singles, measured on RANKS so that it is comparable between assays whose scales differ. See
`epistasis` for why the variance version is not comparable across libraries.

*Ruggedness.* Local optima per 10^5 CONNECTED variants, a local optimum being a variant
scoring at least as high as every neighbour. Two normalisations matter and both are applied.
Dividing by library size stops the raw count from re-importing the size collinearity the
whole exercise exists to break. Restricting to variants that HAVE a neighbour stops a sparse
library from reporting itself as maximally rugged: a substitution scan that samples doubles
thinly leaves most variants with no measured Hamming-1 neighbour at all, and an isolated
variant satisfies "at least as high as every neighbour" vacuously. Counted the naive way GFP
returns 62,724 local optima per 10^5 -- 63% of the library -- which is a statement about
ProteinGym's sampling, not about the landscape. The connected fraction is reported next to
the metric so a low one can be seen for what it is.

*Navigability.* The fraction of variants from which some strictly-increasing single-step
path reaches a target. Computed by processing variants in descending score and propagating
reachability backwards, which is linear in the number of edges; the naive per-variant search
is not run.

*Seed-to-target distance.* Median over targets of the minimum mutation-set distance from the
seeding stratum, in substitutions. This is the quantity the seeding rule controls and the one
that differs most between a combinatorial library and a substitution scan.

The remaining two, target density and dynamic range, are direct summaries and are included so
that the decorrelation table is computed on one consistent population -- the post-endpoint
library each campaign would actually search.

Notes:
    - Compute landscape covariates for each DMS library from its score table alone.
    - DMS table (mutant, score) -> epistasis, ruggedness, navigability, density, range,
      distance.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("MLDEX_DATA_DIR", ROOT / "data" / "libraries"))
OUT = ROOT / "results" / "tables"

_MUT = re.compile(r"^([A-Z])(\d+)([A-Z*])$")

# Minimum fraction of a library's multi-mutants whose constituent singles are all
# measured, below which epistasis is reported as null rather than as a number.
MIN_EPISTASIS_COVERAGE = 0.25

# Minimum fraction of a library's variants that HAVE a measured Hamming-1 neighbour, below
# which ruggedness and navigability are reported as null rather than as numbers. Both are
# graph statistics, and a graph built from a thinly sampled library is mostly isolated
# vertices: GCN4 is 7% connected and reports 21,081 local optima per 1e5, PARD3b is 37% and
# reports 29,106. Those are statements about what ProteinGym assayed, not about the
# landscape, and left in they dominate every correlation the covariate model rests on.
MIN_CONNECTED_FRACTION = 0.50


def parse_mutant(s: str) -> tuple[tuple[int, str], ...] | None:
    """'A23V:K54R' -> ((23,'V'),(54,'R')). None if any token is unparseable."""
    if not isinstance(s, str) or not s:
        return ()
    out = []
    for tok in s.split(":"):
        m = _MUT.match(tok.strip())
        if not m:
            return None
        out.append((int(m.group(2)), m.group(3)))
    return tuple(sorted(out))


def load_library(name: str) -> pd.DataFrame:
    """Return (mut, score, n_mut) for one library, dropping unparseable mutant strings."""
    df = pd.read_csv(DATA / f"{name}.csv")
    score_col = next(c for c in ("Norm_Score_1", "DMS_score", "DMS_Score")
                     if c in df.columns)
    muts = df["mutant"].map(parse_mutant)
    keep = muts.notna()
    out = pd.DataFrame({"mut": muts[keep], "score": df.loc[keep, score_col].astype(float)})
    out["n_mut"] = out["mut"].map(len)
    return out.reset_index(drop=True)


def _neighbour_groups(muts: list[tuple]) -> list[list[int]]:
    """Indices grouped so that every pair inside a group differs at exactly one position."""
    buckets: dict[tuple, list[int]] = defaultdict(list)
    for i, m in enumerate(muts):
        for j in range(len(m)):
            buckets[m[:j] + m[j + 1:]].append(i)
        if m:
            buckets[m].append(i)
    return [v for v in buckets.values() if len(v) > 1]


def epistasis(df: pd.DataFrame) -> dict:
    """Departure of the multi-mutants from an additive model over their constituent singles.

    Two metrics, and the RANK one is primary. ProteinGym normalises each assay separately
    and the underlying measurements are variously linear, log-ratio and enrichment scores,
    so an additive model fitted on one library's scale is not comparable with another's:
    summing four single-mutant deviations on a linear fitness scale can predict values far
    outside the observed range, and the resulting 1 - R^2 is unbounded above. Measured that
    way GB1 returns 45, which says the linear-additive model is wrong for that assay -- not
    that GB1 is forty-five times more epistatic than a library returning 1.

    `epistasis_rank` = 1 - Spearman(additive prediction, observed) is invariant under any
    monotone transform of fitness, so it is comparable across assays whose scales differ,
    which is exactly the comparison the decorrelation table needs. It is bounded in [0, 2]
    and 0 means the additive ORDERING is perfect. `epistasis_1_minus_r2` is retained as a
    within-library diagnostic and should not be compared across libraries.

    Restricted to multi-mutants whose singles are all measured; that coverage is reported,
    because a library where few multi-mutants qualify gives an estimate on an
    unrepresentative subset.
    """
    from scipy.stats import spearmanr
    singles = {m[0]: s for m, s in zip(df["mut"], df["score"]) if len(m) == 1}
    wt_rows = df.loc[df["n_mut"] == 0, "score"]
    wt_found = bool(len(wt_rows))
    wt = float(wt_rows.iloc[0]) if wt_found else float(df["score"].median())
    multi = df[df["n_mut"] >= 2]
    blank = {"epistasis_rank": np.nan, "epistasis_1_minus_r2": np.nan, "epistasis_n": 0,
             "epistasis_coverage": 0.0, "wt_score": wt, "wt_in_table": wt_found}
    if not len(multi) or not singles:
        return blank
    pred, obs = [], []
    for m, s in zip(multi["mut"], multi["score"]):
        if all(x in singles for x in m):
            pred.append(wt + sum(singles[x] - wt for x in m))
            obs.append(s)
    cov = len(obs) / len(multi)
    if len(obs) < 30 or cov < MIN_EPISTASIS_COVERAGE:
        # A count floor is not enough. PARD3b clears 30 usable multi-mutants at 1.9%
        # coverage, and an additive residual measured on 1.9% of a library's combinations
        # describes which combinations happened to be assayed as much as it describes the
        # landscape. Below the floor the value is null, for the same reason a substitution
        # library's is: better absent than quietly unrepresentative.
        return {**blank, "epistasis_n": len(obs), "epistasis_coverage": cov,
                "epistasis_null_reason": f"coverage {cov:.3f} below "
                                         f"{MIN_EPISTASIS_COVERAGE} or n<30"}
    pred, obs = np.asarray(pred), np.asarray(obs)
    ss_res = float(((obs - pred) ** 2).sum())
    ss_tot = float(((obs - obs.mean()) ** 2).sum())
    rho = float(spearmanr(pred, obs).correlation)
    return {"epistasis_rank": 1.0 - rho,
            "epistasis_1_minus_r2": ss_res / ss_tot if ss_tot > 0 else np.nan,
            "epistasis_n": len(obs), "epistasis_coverage": len(obs) / len(multi),
            "wt_score": wt, "wt_in_table": wt_found}


def ruggedness_and_navigability(df: pd.DataFrame, target_mask: np.ndarray) -> dict:
    """Local optima per 1e5, and the fraction of variants with an uphill path to a target."""
    muts = list(df["mut"])
    score = df["score"].to_numpy(float)
    n = len(muts)
    groups = _neighbour_groups(muts)

    best_nb = np.full(n, -np.inf)
    adj_up: list[list[int]] = [[] for _ in range(n)]
    for g in groups:
        gs = score[g]
        order = np.argsort(-gs)
        top, second = g[order[0]], (g[order[1]] if len(order) > 1 else None)
        for i in g:
            cand = score[top] if i != top else (score[second] if second is not None
                                                else -np.inf)
            if cand > best_nb[i]:
                best_nb[i] = cand
        for i in g:
            if score[top] > score[i]:
                adj_up[i].append(top)

    has_nb = np.isfinite(best_nb)
    is_opt = has_nb & (score >= best_nb)
    reaches = target_mask.copy()
    for i in np.argsort(-score):
        if reaches[i]:
            continue
        for j in adj_up[i]:
            if reaches[j]:
                reaches[i] = True
                break
    n_conn = int(has_nb.sum())
    frac = float(has_nb.mean())
    usable = n_conn > 0 and frac >= MIN_CONNECTED_FRACTION
    return {"n_local_optima": int(is_opt.sum()),
            "local_optima_per_1e5": (1e5 * float(is_opt.sum()) / n_conn) if usable else None,
            "connected_fraction": frac,
            "navigability": float(reaches[has_nb].mean()) if usable else None,
            "graph_null_reason": (None if usable else
                                  f"connected fraction {frac:.2f} below "
                                  f"{MIN_CONNECTED_FRACTION}"),
            "n_edges_uphill": int(sum(len(a) for a in adj_up))}


def seed_to_target(df: pd.DataFrame, target_mask: np.ndarray,
                   seed_frac: float = 0.30) -> dict:
    """Median substitutions from the seeding stratum to the nearest target.

    The seeding stratum is the lowest-scoring `seed_frac` of the non-target library, which
    is what a campaign that cannot see the labels approximates. Distance between two
    variants is the size of the symmetric difference of their mutation sets.
    """
    tgt = [set(m) for m in df.loc[target_mask, "mut"]]
    if not tgt:
        return {"seed_to_target_median": np.nan, "seed_to_target_min": np.nan}
    pool = df[~target_mask].nsmallest(max(1, int(seed_frac * (~target_mask).sum())),
                                      "score")
    sample = pool["mut"].sample(min(2000, len(pool)), random_state=0)
    d = [min(len(set(m) ^ t) for t in tgt) for m in sample]
    return {"seed_to_target_median": float(np.median(d)),
            "seed_to_target_min": float(np.min(d))}


def covariates(name: str, r_top: float = 0.95, n_start: int = 1000,
               n_gain: int = 100, n_cycles: int = 40,
               library_type: str = "substitution",
               endpoint: str = "percentile", percentile: float = 0.001) -> dict:
    """Landscape covariates for one library.

    `library_type` is not cosmetic. Epistasis is an additive-model residual over multi-mutants
    whose constituent singles are measured, and a full-substitution scan does not sample the
    combinations that make that quantity mean what it is meant to mean: its multi-mutants are
    an opportunistic tail, not a designed combinatorial block, so the residual measures the
    tail's composition as much as the landscape's epistasis. PHOT is the limiting case --
    one of its 165,407 multi-mutants has all its singles measured, coverage 6e-6.

    For `library_type == "substitution"` epistasis is therefore returned as None. NOT zero,
    not NaN-that-later-fills, not a default: a null that survives to the covariate table and
    is excluded from the model, so a substitution library cannot silently contribute an
    epistasis point it has no standing to supply.
    """
    if library_type not in ("substitution", "combinatorial"):
        raise ValueError(f"library_type must be substitution|combinatorial, got {library_type!r}")
    df = load_library(name)
    score = df["score"].to_numpy(float)
    if endpoint == "percentile":
        # PRIMARY endpoint. A fraction-of-maximum threshold makes the target count a
        # property of the score distribution's upper tail rather than of the design: on this
        # set it returns exactly ONE target on 7 of the 16 libraries, at which point a
        # contrast between two near-zero success rates is arithmetic rather than evidence.
        # H1 is a between-library comparison and needs a target definition that means the
        # same thing in each, so the percentile is primary and the fraction is secondary.
        thr = float(np.quantile(score, 1.0 - percentile))
        tmask = score >= thr
    elif endpoint == "fraction_of_maximum":
        thr = r_top * score.max()
        tmask = score >= thr
    else:
        raise ValueError(f"endpoint must be percentile|fraction_of_maximum, got {endpoint!r}")
    n = len(df)
    rec = {
        "library": name,
        "endpoint": endpoint,
        "size": n,
        "n_targets": int(tmask.sum()),
        "density_per_1e5": 1e5 * float(tmask.sum()) / n,
        "budget_fraction_pct": 100.0 * (n_start + n_cycles * n_gain) / n,
        "frac_multi_mutant": float((df["n_mut"] >= 2).mean()),
        "max_mutation_order": int(df["n_mut"].max()),
        "n_positions_mutated": int(len({p for m in df["mut"] for p, _ in m})),
        "dynamic_range_iqr": float(np.subtract(*np.percentile(score, [75, 25]))),
        "dynamic_range_max_over_median": (float(score.max() / np.median(score))
                                          if np.median(score) > 0 else np.nan),
    }
    rec["library_type"] = library_type
    if library_type == "combinatorial":
        rec.update(epistasis(df))
    else:
        rec.update({"epistasis_rank": None, "epistasis_1_minus_r2": None,
                    "epistasis_n": None, "epistasis_coverage": None,
                    "wt_score": None, "wt_in_table": None,
                    "epistasis_null_reason": "substitution library; not a designed "
                                             "combinatorial block (see covariates.__doc__)"})
    rec.update(ruggedness_and_navigability(df, tmask))
    rec.update(seed_to_target(df, tmask))
    return rec


def _library_types(cfg: Path) -> dict:
    """library -> library_type, read from config. Never inferred from the data.

    Inferring the type from the mutation-order histogram would make the epistasis rule
    depend on the library's contents, which is exactly the per-library-after-inspection
    decision the pre-registration forbids. A library with no declared type is skipped.
    """
    if not cfg.exists():
        print(f"[landscape] no config at {cfg}; nothing to do")
        return {}
    import yaml
    d = yaml.safe_load(cfg.read_text()) or {}
    out = {}
    for section in ("pinned", "libraries"):
        for e in (d.get(section) or []):
            if isinstance(e, dict) and e.get("name") and e.get("library_type"):
                out[e["name"]] = e["library_type"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--libraries", nargs="*",
                    default=sorted(p.stem for p in DATA.glob("*.csv")))
    ap.add_argument("--config", default=str(ROOT / "config" / "libraries.yaml"),
                    help="source of library_type per library; required for epistasis")
    ap.add_argument("--out", default=str(OUT / "landscape_covariates.csv"))
    ap.add_argument("--endpoint", default="percentile",
                    choices=["percentile", "fraction_of_maximum"])
    ap.add_argument("--percentile", type=float, default=0.001)
    args = ap.parse_args()

    types = _library_types(Path(args.config))
    rows = []
    for name in args.libraries:
        lt = types.get(name)
        if lt is None:
            print(f"[landscape] {name}: SKIPPED -- no library_type in {args.config}. "
                  f"Add it; the type is not guessed.", flush=True)
            continue
        print(f"[landscape] {name} ({lt}) ...", flush=True)
        rows.append(covariates(name, library_type=lt, endpoint=args.endpoint,
                               percentile=args.percentile))
        print("  " + "  ".join(f"{k}={v}" for k, v in rows[-1].items()
                               if k in ("size", "n_targets", "density_per_1e5",
                                        "epistasis_rank", "local_optima_per_1e5",
                                        "navigability")), flush=True)
    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    num = out.select_dtypes(include=[np.number])
    keep = [c for c in ("size", "density_per_1e5", "budget_fraction_pct",
                        "epistasis_rank", "local_optima_per_1e5", "navigability",
                        "seed_to_target_median", "dynamic_range_iqr") if c in num]
    corr = num[keep].corr(method="spearman")
    corr.to_csv(Path(args.out).with_name("landscape_covariate_correlations.csv"))
    print("\nSpearman correlations across libraries:")
    print(corr.round(2).to_string())
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
