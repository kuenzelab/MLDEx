#!/usr/bin/env python3
# MLDEx - Table 1 and Figure 3 recomputed on a matched measurement budget
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Table 1 and Figure 3 recomputed on a matched measurement budget.

The span table compares three quantities on one scale: the empirical-Bayes shrunken span
of the representation factor, of the regressor factor, and the 10 -> 100 batch-size
contrast. As previously fitted, all three come from a GEE on `success` as the runs
terminated. But termination is defined in cycles, so the batch arm's outcome embeds the
measurement budget each batch size happened to consume, while the representation and
regressor arms do not vary the budget at all. The paired difference
`representation - batch` was therefore putting a budget-confounded quantity against an
unconfounded one.

Refitting the identical model on an outcome scored at a fixed number of acquired assays
puts every factor on the same budget. Both outcomes are reported side by side; nothing is
replaced silently.

The estimator is imported from 11_stratified.py rather than reimplemented, so the two
tables differ in the outcome and in nothing else.

No new simulation. Reads results/derived/{runs,cycles}.parquet.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

warnings.filterwarnings("ignore")
T = S.TABLES
DERIVED = S.ROOT / "results" / "derived"
BUDGET = 400


def _import_stratified():
    """Import 11_stratified.py by path (the leading digits make it a non-identifier)."""
    p = Path(__file__).resolve().parent / "11_stratified.py"
    spec = importlib.util.spec_from_file_location("_strat", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_strat"] = mod
    spec.loader.exec_module(mod)
    return mod


def build_outcomes() -> pd.DataFrame:
    """build_outcomes.
    
    Notes:
        - censored-excluded sensitivity: NaN drops the run from the GEE rather than
          scoring it
    """
    r = pd.read_parquet(DERIVED / "runs.parquet")
    r = r[r["n_start"] <= S.PRIMARY_NSTART_MAX].copy()
    c = pd.read_parquet(DERIVED / "cycles.parquet",
                        columns=["run_id", "cycle", "best_known_after"])
    m = c.merge(r[["run_id", "target"]], on="run_id", how="inner")
    hit = (m[m["best_known_after"] >= m["target"]]
           .groupby("run_id")["cycle"].min().rename("hit_cycle"))
    r = r.merge(hit, on="run_id", how="left")
    acq_to_success = r["n_gain"] * r["hit_cycle"]
    acq_used = r["n_gain"] * r["n_cycles_completed"]
    r["success_matched"] = (acq_to_success <= BUDGET).fillna(False).astype(int)
    r["censored"] = ((acq_to_success.isna()) & (acq_used < BUDGET)).astype(int)
    r["success_matched_excl"] = np.where(r["censored"] == 1, np.nan, r["success_matched"])
    return r


def spans_for(strat, runs: pd.DataFrame, outcome: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run 11_stratified's span machinery against an arbitrary binary outcome column."""
    d = runs.copy()
    d["success"] = d[outcome]
    rows, diffs = [], []
    for ds in [None] + S.DATASET_ORDER:
        name = "pooled" if ds is None else ds
        m = strat.fit_library(d, ds)
        p, se = m.params, m.bse
        pick = lambda pre: (np.array([p[i] for i in p.index if i.startswith(pre)]),
                            np.array([se[i] for i in p.index if i.startswith(pre)]))
        rep_b, rep_s = pick("C(representation)")
        reg_b, reg_s = pick("C(regressor)")
        ng_b, ng_s = pick("C(ngain)")
        rep_d = strat.eb_span_draws(rep_b, rep_s)
        reg_d = strat.eb_span_draws(reg_b, reg_s)
        ng_draws = np.abs(strat.RNG.normal(float(ng_b[-1]), float(ng_s[-1]), strat.N_BOOT))
        for lab, dr, pt in (("representation", rep_d, np.median(rep_d)),
                            ("regressor", reg_d, np.median(reg_d)),
                            ("batch 10->100", ng_draws, abs(float(ng_b[-1])))):
            lo, hi = np.percentile(dr, [2.5, 97.5])
            rows.append({"outcome": outcome, "stratum": name, "quantity": lab,
                         "eb_span": float(pt), "ci_lo": float(lo), "ci_hi": float(hi)})
        for lab, d1, d2 in (("regressor - batch", reg_d, ng_draws),
                            ("representation - batch", rep_d, ng_draws),
                            ("regressor - representation", reg_d, rep_d)):
            dd = d1 - d2
            lo, hi = np.percentile(dd, [2.5, 97.5])
            diffs.append({"outcome": outcome, "stratum": name, "contrast": lab,
                          "diff": float(np.median(dd)), "ci_lo": float(lo),
                          "ci_hi": float(hi), "excludes_zero": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def main() -> None:
    strat = _import_stratified()
    runs = build_outcomes()
    print(f"matched-budget spans on {len(runs):,} runs, budget = {BUDGET} acquired assays")
    print(f"  censored (stopped early, no success, before the budget): "
          f"{100 * runs['censored'].mean():.1f}%")

    sp_a, df_a = spans_for(strat, runs, "success")
    sp_b, df_b = spans_for(strat, runs, "success_matched")
    sp_c, df_c = spans_for(strat, runs[runs["censored"] == 0], "success_matched")
    sp_c["outcome"] = "success_matched_excl"
    df_c["outcome"] = "success_matched_excl"
    SP = pd.concat([sp_a, sp_b, sp_c], ignore_index=True)
    DF = pd.concat([df_a, df_b, df_c], ignore_index=True)
    SP.to_csv(T / "spans_by_outcome.csv", index=False)
    DF.to_csv(T / "span_differences_by_outcome.csv", index=False)

    piv = SP.pivot_table(index=["stratum", "quantity"], columns="outcome", values="eb_span")
    print("\n  EB spans (log-odds), as terminated vs matched budget:")
    print(piv.round(3).to_string())

    print("\n  paired differences, sign and significance:")
    for st in ["pooled"] + S.DATASET_ORDER:
        for ct in ["representation - batch", "regressor - batch"]:
            a = DF[(DF["stratum"] == st) & (DF["contrast"] == ct)
                   & (DF["outcome"] == "success")].iloc[0]
            b = DF[(DF["stratum"] == st) & (DF["contrast"] == ct)
                   & (DF["outcome"] == "success_matched")].iloc[0]
            flag = ""
            if np.sign(a["diff"]) != np.sign(b["diff"]):
                flag = "  SIGN FLIPS"
            elif a["excludes_zero"] and not b["excludes_zero"]:
                flag = "  loses significance"
            elif not a["excludes_zero"] and b["excludes_zero"]:
                flag = "  gains significance"
            print(f"    {st:7s} {ct:26s} {a['diff']:+6.3f} -> {b['diff']:+6.3f}"
                  f"  [{b['ci_lo']:+.3f},{b['ci_hi']:+.3f}]{flag}")

    macros = {}
    for st in ["pooled"] + S.DATASET_ORDER:
        k = st.lower()
        for q, tag in (("representation", "repr"), ("regressor", "regr"),
                       ("batch 10->100", "batch")):
            v = SP[(SP["stratum"] == st) & (SP["quantity"] == q)
                   & (SP["outcome"] == "success_matched")]["eb_span"].iloc[0]
            macros[f"spanmatched_{tag}_{k}"] = round(float(v), 3)
        b = DF[(DF["stratum"] == st) & (DF["contrast"] == "representation - batch")
               & (DF["outcome"] == "success_matched")].iloc[0]
        macros[f"spanmatched_repr_minus_batch_{k}"] = round(float(b["diff"]), 3)
        macros[f"spanmatched_repr_minus_batch_excl0_{k}"] = bool(b["excludes_zero"])
    (T / "spans_matched_summary.json").write_text(json.dumps(macros, indent=2, sort_keys=True))
    print(f"\nwrote 2 tables + spans_matched_summary.json ({len(macros)} values)")


if __name__ == "__main__":
    main()
