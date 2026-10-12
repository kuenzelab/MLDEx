#!/usr/bin/env python3
# MLDEx - B.2.2 / B.2.3 --- factor rank vectors with scenario-bootstrap probabilities
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""B.2.2 / B.2.3 --- factor rank vectors with scenario-bootstrap probabilities.

The main text states that no library reproduces the factor ordering obtained by pooling.
Figure 2b shows the ranks but carries no uncertainty, so the claim cannot be checked from
it: two orderings can differ in the point estimate while being indistinguishable, and a
ranking of five factors has 120 possible values, most of which are never ruled out by three
seeds. This script attaches a probability to every rank.

The resampling unit is the scenario --- the (library, n_start, n_gain, seed) cell --- which
is the same unit every other interval in this study uses. Within a draw the whole partial
eta-squared computation is repeated from scratch: cells are re-aggregated from the
resampled scenarios, the ANOVA is refitted, and the five factors are ranked. The output is
therefore the sampling distribution of the ranking, not of the effect sizes.

Three quantities:

  1. P(factor f has rank r) for every factor and stratum, and the modal rank vector.
  2. P(stratum's rank vector equals the pooled rank vector) --- the direct test of the
     claim in the abstract, which asserts this is zero for all four libraries.
  3. P(representation outranks regressor), per stratum. On RASK the two partial
     eta-squared values are 0.086 and 0.060 from 48 scenarios, and that swap is cited in
     the abstract, so it needs a probability attached whichever way it lands.

Memory: one resampled cell table at a time, dropped before the next draw.

No new simulation. Reads results/derived/runs.parquet.
"""

from __future__ import annotations

import json
import sys
import warnings
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

warnings.filterwarnings("ignore")
T = S.TABLES
RNG = np.random.default_rng(20260731)
N_BOOT = int(__import__("os").environ.get("RANK_NBOOT", "600"))
CLUSTER = ["dataset", "n_start", "n_gain", "seed"]
FACS = ["embedding", "model", "n_gain", "acquisition", "n_start"]
LABEL = {"embedding": "representation", "model": "regressor", "n_gain": "batch size",
         "acquisition": "acquisition policy", "n_start": "initial set size"}


def _eta_sq(cell: pd.DataFrame, factors: list[str]) -> pd.Series:
    """Partial eta-squared, identical to the estimator in 10_gates45.py."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    f = "success_ratio ~ " + " + ".join(f"C({c})" for c in factors)
    m = smf.ols(f, data=cell).fit()
    a = sm.stats.anova_lm(m, typ=2)
    res = float(a.loc["Residual", "sum_sq"])
    out = a["sum_sq"] / (a["sum_sq"] + res)
    out.index = [i.replace("C(", "").replace(")", "") for i in out.index]
    return out.drop("Residual")


def _cells(runs: pd.DataFrame, extra: list[str]) -> pd.DataFrame:
    c = (runs.groupby(extra + FACS, observed=True)["success"]
         .agg(["mean", "size"]).reset_index()
         .rename(columns={"mean": "success_ratio"}))
    return c[c["size"] >= 2]


def _rank_of(e: pd.Series) -> tuple[str, ...]:
    """Factors ordered by decreasing partial eta-squared."""
    return tuple(e.reindex(FACS).sort_values(ascending=False).index)


def bootstrap_ranks(runs: pd.DataFrame, ds: str | None) -> tuple[dict, tuple, list]:
    """Sampling distribution of the factor ranking within one stratum."""
    d = runs if ds is None else runs[runs["dataset"] == ds]
    extra = ["dataset"] if ds is None else []
    obs = _eta_sq(_cells(d, extra), (["dataset"] if ds is None else []) + FACS)
    obs_vec = _rank_of(obs)

    keys = d[CLUSTER].drop_duplicates().reset_index(drop=True)
    groups = {k: g for k, g in d.groupby(CLUSTER, observed=True)}
    idx = list(groups.keys())
    vecs = []
    for _ in range(N_BOOT):
        pick = [idx[i] for i in RNG.integers(0, len(idx), len(idx))]
        rs = pd.concat([groups[k] for k in pick], ignore_index=True)
        try:
            e = _eta_sq(_cells(rs, extra), (["dataset"] if ds is None else []) + FACS)
            vecs.append(_rank_of(e))
        except Exception:
            pass
        del rs
    return {"observed": obs, "n_ok": len(vecs)}, obs_vec, vecs


def main() -> None:
    """main.
    
    Notes:
        - also the probability the stratum's own modal vector is the true one
    """
    runs = S.load_runs()
    runs = runs[runs["n_start"] <= S.PRIMARY_NSTART_MAX]
    print(f"rank vectors on {len(runs):,} runs, {N_BOOT} scenario-bootstrap draws")

    strata = ["pooled"] + S.DATASET_ORDER
    store = {}
    for name in strata:
        ds = None if name == "pooled" else name
        info, vec, vecs = bootstrap_ranks(runs, ds)
        store[name] = (info, vec, vecs)
        print(f"  {name:7s} observed ranking: "
              + " > ".join(LABEL[f] for f in vec) + f"   ({info['n_ok']}/{N_BOOT} draws)")

    rows = []
    for name in strata:
        info, vec, vecs = store[name]
        n = len(vecs)
        for f in FACS:
            ranks = np.array([v.index(f) + 1 for v in vecs])
            p = {r: float((ranks == r).mean()) for r in range(1, 6)}
            rows.append({"stratum": name, "factor": LABEL[f],
                         "partial_eta_sq": float(info["observed"].get(f, np.nan)),
                         "observed_rank": vec.index(f) + 1,
                         "modal_rank": int(np.bincount(ranks, minlength=6)[1:].argmax() + 1),
                         **{f"p_rank_{r}": p[r] for r in range(1, 6)},
                         "p_modal": max(p.values())})
    R = pd.DataFrame(rows)

    pooled_vec = store["pooled"][1]
    rows2 = []
    for name in strata[1:]:
        info, vec, vecs = store[name]
        p_match = float(np.mean([v == pooled_vec for v in vecs]))
        cnt = {}
        for v in vecs:
            cnt[v] = cnt.get(v, 0) + 1
        modal_vec, modal_n = max(cnt.items(), key=lambda kv: kv[1])
        rows2.append({"stratum": name,
                      "observed_vector": " > ".join(LABEL[f] for f in vec),
                      "equals_pooled_observed": vec == pooled_vec,
                      "p_equals_pooled": p_match,
                      "modal_vector": " > ".join(LABEL[f] for f in modal_vec),
                      "p_modal_vector": modal_n / len(vecs),
                      "n_distinct_vectors": len(cnt)})
        print(f"  {name:7s} P(ranking = pooled ranking) = {p_match:.3f}   "
              f"modal vector carries {modal_n / len(vecs):.3f}, "
              f"{len(cnt)} distinct orderings seen")
    M = pd.DataFrame(rows2)

    rows3 = []
    for name in strata:
        info, vec, vecs = store[name]
        p = float(np.mean([v.index("embedding") < v.index("model") for v in vecs]))
        rows3.append({"stratum": name,
                      "eta_representation": float(info["observed"].get("embedding", np.nan)),
                      "eta_regressor": float(info["observed"].get("model", np.nan)),
                      "p_representation_outranks_regressor": p})
        print(f"  {name:7s} P(representation outranks regressor) = {p:.3f}")
    P = pd.DataFrame(rows3)

    R.to_csv(T / "rank_probabilities.csv", index=False)
    M.to_csv(T / "rank_vector_vs_pooled.csv", index=False)
    P.to_csv(T / "rank_repr_vs_regr.csv", index=False)

    macros = {"rank_nboot": N_BOOT,
              "rank_pooled_vector": " > ".join(LABEL[f] for f in pooled_vec),
              "rank_any_matches_pooled": bool(M["equals_pooled_observed"].any()),
              "rank_p_match_max": round(float(M["p_equals_pooled"].max()), 3),
              "rank_p_match_min": round(float(M["p_equals_pooled"].min()), 3)}
    for r in P.itertuples():
        macros[f"rank_p_repr_gt_regr_{r.stratum}"] = round(
            float(r.p_representation_outranks_regressor), 3)
    for r in M.itertuples():
        macros[f"rank_p_pooled_{r.stratum}"] = round(float(r.p_equals_pooled), 3)
        macros[f"rank_p_modal_{r.stratum}"] = round(float(r.p_modal_vector), 3)
    (T / "rank_vector_summary.json").write_text(json.dumps(macros, indent=2, sort_keys=True))
    print(f"\nwrote 3 tables + rank_vector_summary.json ({len(macros)} values)")


if __name__ == "__main__":
    main()
