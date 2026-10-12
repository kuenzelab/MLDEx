#!/usr/bin/env python3
# MLDEx - B.5.1 endpoint robustness, and B.6.1 the budget fraction as a library-level covariate
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""B.5.1 endpoint robustness, and B.6.1 the budget fraction as a library-level covariate.

B.5.1. Success is defined as reaching 0.95 of a library's maximum. Nothing in the design
    privileges that number, and every headline contrast is conditioned on it, so the
    contrasts are repeated at 0.90 and 0.99 of the maximum and at two fixed percentiles of
    the filtered library (top 1% and top 0.1%), which are the natural scale-free
    alternatives.

    One asymmetry has to be stated rather than analysed away. Runs terminated on reaching
    0.95, so for any threshold ABOVE it a run that stopped is right-censored: it might have
    continued and reached the higher bar. Thresholds at or below 0.95 are recovered exactly
    from the trajectory; 0.99 is a lower bound on success and is reported as one, with the
    censored fraction alongside. The percentile targets fall below 0.95 of the maximum on
    every library here, so they are exact.

B.6.1. The four libraries differ in the fraction of themselves a campaign can afford to
    measure -- from 51.4% on YAP1 to 3.0% on PHOT -- and that fraction is a candidate
    explanation for the difficulty ordering that target density does not supply. It is
    added as a library-level covariate. With four libraries this is descriptive: two
    covariates and four points cannot be separated, and the collinearity is reported rather
    than resolved.

No new simulation. Reads results/derived/{runs,cycles}.parquet.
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
DERIVED = S.ROOT / "results" / "derived"
RNG = np.random.default_rng(20260804)
NBOOT = 2000
PAIR = ["dataset", "n_start", "seed"]


def _thresholds() -> pd.DataFrame:
    """Score threshold per library for each endpoint definition."""
    rows = []
    for ds in S.DATASETS:
        d = pd.read_csv(S.ROOT / "Data" / "Protein_Gym_Datasets" / f"{ds}.csv",
                        low_memory=False).rename(columns={"ΔΔG": "ddg"})
        g = pd.to_numeric(d["ddg"], errors="coerce")
        y = pd.to_numeric(d["Norm_Score_1"], errors="coerce").round(3)[g <= 0.5]
        mx = float(y.max())
        for lab, thr in (("0.90 of max", 0.90 * mx), ("0.95 of max", 0.95 * mx),
                         ("0.99 of max", 0.99 * mx),
                         ("top 1%", float(y.quantile(0.99))),
                         ("top 0.1%", float(y.quantile(0.999)))):
            rows.append({"dataset": ds, "endpoint": lab, "threshold": round(thr, 4),
                         "n_at_or_above": int((y >= thr).sum()),
                         "above_reported_target": bool(thr > 0.95 * mx + 1e-9)})
    return pd.DataFrame(rows)


def _outcomes(thr: pd.DataFrame) -> pd.DataFrame:
    """Success under each endpoint, read off the per-cycle trajectory.
    
    Notes:
        - a run that stopped on the reported target cannot be observed above it
    """
    r = pd.read_parquet(DERIVED / "runs.parquet")
    r = r[r["n_start"] <= S.PRIMARY_NSTART_MAX]
    c = pd.read_parquet(DERIVED / "cycles.parquet",
                        columns=["run_id", "cycle", "best_known_after"])
    best = c.groupby("run_id")["best_known_after"].max().rename("best_reached")
    r = r.merge(best, on="run_id", how="left")
    out = []
    for e, g in thr.groupby("endpoint"):
        m = r.merge(g[["dataset", "threshold", "above_reported_target"]], on="dataset")
        m["win"] = (m["best_reached"] >= m["threshold"]).astype(float)
        m["censored"] = (m["above_reported_target"]
                         & (m["final_status"].astype(str) == "success")
                         & (m["win"] == 0)).astype(float)
        m["endpoint"] = e
        out.append(m[["dataset", "n_start", "n_gain", "seed", "acquisition",
                      "embedding", "model", "endpoint", "win", "censored"]])
    return pd.concat(out, ignore_index=True)


def _boot(a: pd.DataFrame, b: pd.DataFrame, on: list[str]) -> tuple[float, float, float]:
    ka = a.groupby(on, observed=True)["win"].mean()
    kb = b.groupby(on, observed=True)["win"].mean()
    j = pd.concat([ka.rename("a"), kb.rename("b")], axis=1).dropna()
    if len(j) < 3:
        return np.nan, np.nan, np.nan
    d = (j["a"] - j["b"]).to_numpy()
    dr = np.array([d[RNG.integers(0, len(d), len(d))].mean() for _ in range(NBOOT)])
    return 100 * d.mean(), 100 * np.percentile(dr, 2.5), 100 * np.percentile(dr, 97.5)


def b51(O: pd.DataFrame, thr: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    print("\n[B.5.1] headline contrasts under alternative endpoints")
    rows = []
    order = ["0.90 of max", "0.95 of max", "0.99 of max", "top 1%", "top 0.1%"]
    for e in order:
        s = O[O["endpoint"] == e]
        cen = float(s["censored"].mean())
        for ds in S.DATASET_ORDER:
            t = s[s["dataset"] == ds]
            ei, lo, hi = _boot(t[t["acquisition"] == "ei"],
                               t[t["acquisition"] == "greedy"], PAIR)
            bl, blo, bhi = _boot(t[t["n_gain"] == 10], t[t["n_gain"] == 100], PAIR)
            rows.append({"endpoint": e, "dataset": ds,
                         "success_pct": 100 * float(t["win"].mean()),
                         "censored_pct": 100 * float(t["censored"].mean()),
                         "ei_minus_greedy": ei, "ei_lo": lo, "ei_hi": hi,
                         "batch_ten_minus_hundred": bl, "batch_lo": blo, "batch_hi": bhi})
        p = pd.DataFrame([x for x in rows if x["endpoint"] == e])
        print(f"  {e:12s} censored {100*cen:4.1f}%   " + "  ".join(
            f"{r.dataset}: EI{r.ei_minus_greedy:+6.1f}" for r in p.itertuples()))
    B = pd.DataFrame(rows)
    macros = {}
    ref = B[B["endpoint"] == "0.95 of max"].set_index("dataset")
    for e in order:
        s = B[B["endpoint"] == e].set_index("dataset")
        macros[f"b51_phot_ei_{e.replace(' ', '_').replace('.', '')}"] = round(
            float(s.loc["PHOT", "ei_minus_greedy"]), 2)
        macros[f"b51_signs_agree_{e.replace(' ', '_').replace('.', '')}"] = bool(
            (np.sign(s["ei_minus_greedy"]) == np.sign(ref["ei_minus_greedy"])).all())
    macros["b51_phot_ei_positive_everywhere"] = bool(
        all(B[B["dataset"] == "PHOT"]["ei_minus_greedy"] > 0))
    macros["b51_batch_negative_everywhere"] = bool(
        all(B["batch_ten_minus_hundred"] < 0))
    macros["b51_max_censored_pct"] = round(float(B["censored_pct"].max()), 1)
    return B, macros


def b61(O: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """b61.
    
    Notes:
        - starting-set quality is the one proposed covariate that is not collinear with
          1/N:
        - it runs 93.1 / 92.5 / 76.9 / 22.0 against a success ordering of 58.0 / 53.3 /
          25.0 /
        - 15.0, so it orders the libraries differently from either of the other two.
          Still not
        - identifiable at four points, but it is examined rather than left unmentioned.
    """
    print("\n[B.6.1] budget fraction as a library-level covariate")
    F = pd.read_csv(T / "library_budget_fraction.csv").set_index("dataset")
    s = (O[O["endpoint"] == "0.95 of max"].groupby("dataset", observed=True)["win"]
         .mean().rename("success"))
    D = F.join(s)
    D["log_budget_fraction"] = np.log(D["budget_fraction"])
    D["log_target_density"] = np.log(D["target_density"])
    _st = pd.read_csv(T / "starting_set_scores.csv")
    _st = (_st.assign(w=_st["frac_of_library_max"] * _st["n_runs"])
           .groupby("dataset")[["w", "n_runs"]].sum())
    D["start_quality"] = 100 * _st["w"] / _st["n_runs"]
    rows = []
    for cov in ("log_budget_fraction", "log_target_density", "start_quality"):
        r = sps.pearsonr(D[cov], D["success"])
        rho = sps.spearmanr(D[cov], D["success"]).statistic
        rows.append({"covariate": cov, "pearson_r": float(r.statistic),
                     "r_squared": float(r.statistic ** 2), "p_value": float(r.pvalue),
                     "spearman": float(rho), "n_libraries": len(D)})
        print(f"  success ~ {cov:22s} r = {r.statistic:+.3f}  R2 = {r.statistic**2:.3f}  "
              f"p = {r.pvalue:.3f}  (n = {len(D)} libraries)")
    coll = sps.pearsonr(D["log_budget_fraction"], D["log_target_density"])
    coll2 = sps.pearsonr(D["start_quality"], D["log_target_density"])
    print(f"  the two covariates: r = {coll.statistic:+.3f} (p = {coll.pvalue:.3f}) --- "
          f"they cannot be separated on four points")
    C = pd.DataFrame(rows)
    macros = {
        "b61_r2_budget": round(float(C[C["covariate"] == "log_budget_fraction"]
                                     ["r_squared"].iloc[0]), 3),
        "b61_r2_density": round(float(C[C["covariate"] == "log_target_density"]
                                      ["r_squared"].iloc[0]), 3),
        "b61_p_budget": round(float(C[C["covariate"] == "log_budget_fraction"]
                                    ["p_value"].iloc[0]), 3),
        "b61_collinearity_r": round(float(coll.statistic), 3),
        "b61_collinearity_start_r": round(float(coll2.statistic), 3),
        "b61_r2_start": round(float(C[C["covariate"] == "start_quality"]
                                    ["r_squared"].iloc[0]), 3),
        "b61_p_start": round(float(C[C["covariate"] == "start_quality"]
                                   ["p_value"].iloc[0]), 3),
        "b61_n_libraries": int(len(D)),
    }
    D.reset_index().to_csv(T / "library_covariates.csv", index=False)
    return C, macros


def main() -> None:
    thr = _thresholds()
    O = _outcomes(thr)
    print(f"B.5.1 / B.6.1 on {O['endpoint'].nunique()} endpoints")
    B, m1 = b51(O, thr)
    C, m2 = b61(O)
    thr.to_csv(T / "endpoint_definitions.csv", index=False)
    B.to_csv(T / "endpoint_sensitivity.csv", index=False)
    C.to_csv(T / "library_covariate_fits.csv", index=False)
    out = {**m1, **m2}
    (T / "endpoint_budget_summary.json").write_text(json.dumps(out, indent=2, sort_keys=True))
    print(f"\nwrote 4 tables + endpoint_budget_summary.json ({len(out)} values)")


if __name__ == "__main__":
    main()
