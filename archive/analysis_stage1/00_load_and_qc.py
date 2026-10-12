#!/usr/bin/env python3
# MLDEx - Stage 0 - load the raw campaign log, quality-control it, and freeze two parquet views
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Stage 0 - load the raw campaign log, quality-control it, and freeze two parquet views.

Inputs
------
results/mldex_master.csv   (~450 MB, cycle-level, one row per MLDE cycle)

Outputs
-------
results/derived/cycles.parquet   cycle-level frame, QC-passing runs only
results/derived/runs.parquet     run-level frame (one row per run_id, last cycle collapsed)
results/tables/qc_*.csv          completeness / design-coverage / sanity tables
results/numbers.json             headline QC numbers used verbatim in the manuscript

The script asserts the experimental design described in the analysis brief and aborts
loudly on any mismatch: a silent schema drift would poison every downstream number.

Notes:
    - The `best_score` column of the raw log is a rounded copy of the float32 running
      best
    - (max deviation 3.0e-8 across all runs), which flips 974 borderline plateau runs
      when
    - compared against `target`. `best_known_after` on the last cycle row keeps full
    - precision and reproduces the `success` flag exactly, so it is what we carry
      forward.
    - reference values from the brief; the pipeline must reproduce them (tolerance 0.15
      pp)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

EXPECTED = {
    "dataset": set(S.DATASETS),
    "embedding": set(S.EMBEDDINGS),
    "model": set(S.MODELS),
    "n_start": set(S.N_START),
    "n_gain": set(S.N_GAIN),
    "acquisition": set(S.ACQUISITIONS),
    "seed": set(S.SEEDS),
}

FACTORS = ["dataset", "embedding", "model", "n_start", "n_gain", "acquisition", "seed"]

RUN_LEVEL_COLS = [
    "dataset", "embedding", "model", "n_start", "n_gain", "acquisition", "seed",
    "delta_excl", "start", "hpo_every",
    "run_id", "success", "n_cycles_used", "best_score", "target", "final_status",
    "wall_s", "uncertainty_source", "library_max", "n_library",
    "best_final", "n_cycles_completed", "cycle",
]

BEST_SOURCE = "best_known_after"

REFERENCE = {
    "n_runs_qc": 133_049,
    "success_all": 0.385,
    "success_by_dataset": {"GFP": 0.575, "YAP1": 0.533, "RASK": 0.250, "PHOT": 0.150},
    "success_by_acquisition": {"greedy": 0.540, "ei": 0.451, "random": 0.164},
    "greedy_by_n_gain": {10: 0.342, 20: 0.472, 50: 0.630, 100: 0.717},
    "greedy_by_n_start": {100: 0.498, 200: 0.527, 500: 0.554, 1000: 0.548, 3000: 0.666},
    "greedy_by_model_top": {"xgboost": 0.631, "ridge": 0.613, "svr": 0.613, "rf": 0.593},
    "greedy_by_model_bottom": {"linear": 0.459, "gaussian_process": 0.414, "mlp": 0.396},
    "greedy_by_embedding_top": {
        "site:esm2_t33_650M": 0.603, "prost_t5": 0.587, "prosst": 0.579,
        "site:prot_t5": 0.571,
    },
    "greedy_best_combo": ("prost_t5", "rf", 0.752),
    "phot_ei_vs_greedy": {"ei": 0.332, "greedy": 0.119},
    "final_status_counts": {"plateau": 81_256, "success": 51_237,
                            "timeout": 459, "max_cycles": 97},
    "library_size": S.LIBRARY_SIZE,
}

TOL = 0.0015

_problems: list[str] = []
_report: list[str] = []


def say(line: str = "") -> None:
    print(line)
    _report.append(line)


def check(ok: bool, msg: str) -> bool:
    if not ok:
        _problems.append(msg)
    return ok


def fmt_pct(x: float) -> str:
    return f"{100 * x:6.2f}%"


def read_master(path: Path) -> pd.DataFrame:
    dtypes = {
        "dataset": "category", "embedding": "category", "model": "category",
        "acquisition": "category", "start": "category",
        "uncertainty_source": "category", "final_status": "category",
        "n_start": "int32", "n_gain": "int32", "seed": "int16", "hpo_every": "int16",
        "success": "int8", "n_cycles_used": "int32", "cycle": "int32",
        "n_library": "int32",
        "delta_excl": "float32", "best_score": "float64", "target": "float64",
        "wall_s": "float64", "library_max": "float64", "n_remaining": "float64",
        "best_known_before": "float64", "best_known_after": "float64",
        "batch_best": "float64", "ndcg_at_10": "float64", "ndcg_at_50": "float64",
        "top_10_recall": "float64", "pool_spearman": "float64",
        "best_true_remaining": "float64", "normalized_regret": "float64",
    }
    t0 = time.time()
    df = pd.read_csv(path, dtype=dtypes, engine="c")
    say(f"read {len(df):,} cycle rows x {df.shape[1]} columns "
        f"in {time.time() - t0:.1f} s ({path.stat().st_size / 1e6:.0f} MB)")
    return df


def verify_design(runs: pd.DataFrame) -> pd.DataFrame:
    """verify_design.
    
    Notes:
        - This is not cosmetic: if the gap were concentrated in one representation or
          one
        - acquisition policy, every pooled comparison would be confounded. It is not -
          the
        - gap is almost entirely one stratum, nStart = 3000, which was never run on the
          two
    """
    say()
    say("=" * 88)
    say("DESIGN VERIFICATION")
    say("=" * 88)
    for col, expected in EXPECTED.items():
        observed = set(runs[col].unique().tolist())
        ok = observed == expected
        check(ok, f"factor levels of {col!r} differ from the brief")
        extra = sorted(map(str, observed - expected))
        missing = sorted(map(str, expected - observed))
        flag = "OK " if ok else "!! "
        say(f"{flag}{col:<12} {len(observed):>3} levels"
            + (f"  MISSING={missing}" if missing else "")
            + (f"  UNEXPECTED={extra}" if extra else ""))

    for col, val in S.CONST_FACTORS.items():
        uniq = sorted(map(str, pd.unique(runs[col]).tolist()))
        ok = len(uniq) == 1 and (uniq[0] == str(val) if isinstance(val, str)
                                 else np.isclose(float(uniq[0]), float(val)))
        check(ok, f"constant factor {col} is not uniformly {val!r} (saw {uniq})")
        say(f"{'OK ' if ok else '!! '}{col:<12} constant = {uniq}")

    lib = runs.groupby("dataset", observed=True)["n_library"].agg(["nunique", "max"])
    say()
    say(f"{'library':<8}{'n_library':>12}{'expected':>12}{'unique':>8}")
    for ds in S.DATASET_ORDER:
        n = int(lib.loc[ds, "max"])
        exp = S.LIBRARY_SIZE[ds]
        ok = (n == exp) and int(lib.loc[ds, "nunique"]) == 1
        check(ok, f"library size for {ds}: observed {n}, expected {exp}")
        say(f"{ds:<8}{n:>12,}{exp:>12,}{int(lib.loc[ds, 'nunique']):>8}"
            + ("" if ok else "   !! MISMATCH"))

    full = int(np.prod([len(v) for v in EXPECTED.values()]))
    obs = len(runs)
    say()
    say(f"full factorial grid          {full:>10,}")
    say(f"runs present after QC        {obs:>10,}   ({100 * obs / full:.1f} % of grid)")
    say(f"cells absent from the log    {full - obs:>10,}")

    levels = {c: sorted(runs[c].unique().tolist()) for c in FACTORS}
    grid = pd.MultiIndex.from_product([levels[c] for c in FACTORS], names=FACTORS)
    present = pd.MultiIndex.from_frame(runs[FACTORS].astype("object"))
    missing = grid.difference(present).to_frame(index=False)

    miss_rows = []
    for col in FACTORS:
        per_level = len(grid) // len(levels[col])
        vc = missing[col].value_counts()
        for lvl in levels[col]:
            n = int(vc.get(lvl, 0))
            miss_rows.append({"factor": col, "level": lvl, "n_missing": n,
                              "n_grid_cells": per_level, "frac_missing": n / per_level})
    miss_tab = pd.DataFrame(miss_rows)

    n3000 = int((missing["n_start"] == 3000).sum())
    say()
    say(f"absent cells attributable to the nStart = 3000 stratum "
        f"{n3000:,} of {len(missing):,} ({100 * n3000 / max(len(missing), 1):.1f} %)")
    say("remaining factors, worst-covered level:")
    other = miss_tab[miss_tab["factor"] != "n_start"]
    for col in [c for c in FACTORS if c != "n_start"]:
        sub = other[other["factor"] == col].sort_values("frac_missing", ascending=False)
        top = sub.iloc[0]
        say(f"   {col:<12} {str(top['level']):<22} {100 * top['frac_missing']:5.1f} % absent")

    say()
    say("nStart availability by library (% of that library x nStart stratum present):")
    avail = (pd.crosstab(runs["dataset"], runs["n_start"])
             / (len(grid) // (len(levels["dataset"]) * len(levels["n_start"]))) * 100)
    say("library " + "".join(f"{s:>9}" for s in levels["n_start"]))
    for ds in S.DATASET_ORDER:
        say(f"{ds:<8}" + "".join(f"{avail.loc[ds, s]:>8.1f}%" for s in levels["n_start"]))
    say()
    say("=> nStart = 3000 is GFP-dominated; its marginal success ratio is NOT comparable")
    say("   with the balanced nStart <= 1000 strata. Handled in 02_statistics.py.")

    miss_tab.to_csv(S.TABLES / "qc_missing_cells_by_factor.csv", index=False)
    missing.to_csv(S.TABLES / "qc_missing_cells.csv", index=False)
    avail.round(3).to_csv(S.TABLES / "qc_nstart_availability_by_library.csv")

    cov = (runs.groupby(FACTORS[:-1], observed=True)["seed"]
              .nunique().rename("n_seeds").reset_index())
    cov_summary = cov["n_seeds"].value_counts().sort_index().rename_axis("seeds_present")
    say()
    say("replicate completeness (cells = dataset x embedding x model x nStart x nGain x acq):")
    for k, v in cov_summary.items():
        say(f"   {int(k)} of 3 seeds : {int(v):>7,} cells")
    return cov, missing, n3000


def _ratio(df: pd.DataFrame) -> float:
    return float(df["success"].mean())


def sanity(runs: pd.DataFrame) -> pd.DataFrame:
    greedy = runs[runs["acquisition"] == "greedy"]
    rows: list[dict] = []

    def add(quantity: str, observed: float, expected: float, unit: str = "%"):
        delta = observed - expected
        ok = abs(delta) <= (TOL if unit == "%" else max(1, 0.001 * expected))
        rows.append({"quantity": quantity, "observed": observed, "expected": expected,
                     "delta": delta, "unit": unit, "match": bool(ok)})
        check(ok, f"sanity mismatch: {quantity} observed {observed} vs expected {expected}")

    add("runs after QC", float(len(runs)), float(REFERENCE["n_runs_qc"]), unit="n")
    add("success ratio, all acquisitions", _ratio(runs), REFERENCE["success_all"])
    for ds, exp in REFERENCE["success_by_dataset"].items():
        add(f"success ratio, {ds}", _ratio(runs[runs["dataset"] == ds]), exp)
    for acq, exp in REFERENCE["success_by_acquisition"].items():
        add(f"success ratio, {acq}", _ratio(runs[runs["acquisition"] == acq]), exp)
    for g, exp in REFERENCE["greedy_by_n_gain"].items():
        add(f"greedy success, nGain={g}", _ratio(greedy[greedy["n_gain"] == g]), exp)
    for s, exp in REFERENCE["greedy_by_n_start"].items():
        add(f"greedy success, nStart={s}", _ratio(greedy[greedy["n_start"] == s]), exp)
    for m, exp in {**REFERENCE["greedy_by_model_top"],
                   **REFERENCE["greedy_by_model_bottom"]}.items():
        add(f"greedy success, model={m}", _ratio(greedy[greedy["model"] == m]), exp)
    for e, exp in REFERENCE["greedy_by_embedding_top"].items():
        add(f"greedy success, repr={e}", _ratio(greedy[greedy["embedding"] == e]), exp)
    emb, mdl, exp = REFERENCE["greedy_best_combo"]
    add(f"greedy success, {emb} x {mdl}",
        _ratio(greedy[(greedy["embedding"] == emb) & (greedy["model"] == mdl)]), exp)
    phot = runs[runs["dataset"] == "PHOT"]
    for acq, exp in REFERENCE["phot_ei_vs_greedy"].items():
        add(f"PHOT success, {acq}", _ratio(phot[phot["acquisition"] == acq]), exp)

    tab = pd.DataFrame(rows)
    say()
    say("=" * 88)
    say("SANITY TABLE (brief section 3 reference values)")
    say("=" * 88)
    say(f"{'quantity':<44}{'observed':>12}{'expected':>12}{'delta':>10}  match")
    for r in tab.itertuples():
        if r.unit == "n":
            o, e, d = f"{r.observed:,.0f}", f"{r.expected:,.0f}", f"{r.delta:+,.0f}"
        else:
            o, e, d = fmt_pct(r.observed), fmt_pct(r.expected), f"{100 * r.delta:+.2f}pp"
        say(f"{r.quantity:<44}{o:>12}{e:>12}{d:>10}  {'OK' if r.match else '!! FAIL'}")
    return tab


def internal_consistency(cycles: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """internal_consistency.
    
    Notes:
        - the rounded `best_score` column must not be used for the success criterion:
        - quantify by how much it would misclassify, and record it for the SI.
        - A timed-out run is killed inside a cycle it had already begun: the log counts
          that
        - cycle in n_cycles_used but never emits a row for it. Every other run closes
          its
        - last cycle. Both rules must hold exactly, otherwise the trajectories are
          truncated
        - in a given (library, nStart, nGain, seed) cell follows an identical
          trajectory.
        - Its 44k rows are therefore ~216 independent observations, not 44k: a Wilson
        - interval computed on the raw run count would be wildly overconfident for that
          arm.
    """
    checks: list[dict] = []

    def note(name: str, ok: bool, detail: str):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})
        check(ok, f"internal consistency: {name} ({detail})")

    dup = int(runs["run_id"].duplicated().sum())
    note("run_id unique in run-level frame", dup == 0, f"{dup} duplicates")

    ids = runs["run_id"].str.split("|")
    rebuilt = (ids.str[0] + "|" + ids.str[1] + "|" + ids.str[2])
    expect = (runs["dataset"].astype(str) + "|" + runs["embedding"].astype(str)
              + "|" + runs["model"].astype(str))
    bad = int((rebuilt != expect).sum())
    note("run_id encodes its factors", bad == 0, f"{bad} rows disagree")

    mism = int((runs["success"].astype(bool)
                != (runs["final_status"].astype(str) == "success")).sum())
    note("success flag == final_status 'success'", mism == 0, f"{mism} rows disagree")

    fin = runs.dropna(subset=["best_final", "target"])
    crit = int((fin["success"].astype(bool)
                != (fin["best_final"] >= fin["target"] - 1e-12)).sum())
    note("success == (best_final >= target)", crit == 0, f"{crit} rows disagree")

    rnd = int((runs["success"].astype(bool)
               != (runs["best_score"] >= runs["target"] - 1e-12)).sum())
    dev = float((runs["best_score"] - runs["best_final"]).abs().max())
    note("rounded best_score deviates only at 1e-7 scale", dev < 1e-6,
         f"max |best_score - best_final| = {dev:.2e}; it would misclassify {rnd} runs")

    tgt = runs.dropna(subset=["target", "library_max"]).copy()
    tgt["ratio"] = tgt["target"] / tgt["library_max"]
    off = int((~np.isclose(tgt["ratio"], 0.95, atol=5e-4)).sum())
    note("target == 0.95 x library_max", off == 0, f"{off} runs deviate")

    tmo = runs["final_status"].astype(str) == "timeout"
    d_norm = int((runs.loc[~tmo, "n_cycles_used"]
                  != runs.loc[~tmo, "n_cycles_completed"]).sum())
    note("n_cycles_used == completed cycles (non-timeout)", d_norm == 0,
         f"{d_norm} of {int((~tmo).sum()):,} runs disagree")
    d_tmo = int((runs.loc[tmo, "n_cycles_used"]
                 != runs.loc[tmo, "n_cycles_completed"] + 1).sum())
    note("n_cycles_used == completed + 1 (timeout)", d_tmo == 0,
         f"{d_tmo} of {int(tmo.sum())} timed-out runs disagree")

    cyc_min = int(cycles["cycle"].min())
    note("cycle index starts at 1", cyc_min == 1, f"min cycle = {cyc_min}")

    cap = int((runs["n_cycles_used"] > S.MAX_CYCLES).sum())
    note(f"no run exceeds the {S.MAX_CYCLES}-cycle budget", cap == 0, f"{cap} runs over budget")

    mono = cycles.sort_values(["run_id", "cycle"])
    dec = int((mono.groupby("run_id", observed=True)["best_known_after"].diff() < -1e-9).sum())
    note("best_known_after is non-decreasing within a run", dec == 0, f"{dec} decreasing steps")

    key = ["dataset", "n_start", "n_gain", "seed"]
    deg_rows = []
    for acq in S.ACQUISITIONS:
        d = runs[runs["acquisition"] == acq]
        g = d.groupby(key, observed=True)
        n_cells = g.ngroups
        frac_identical = float((g["success"].nunique() == 1).mean())
        deg_rows.append({
            "acquisition": acq, "n_runs": int(len(d)), "n_cells": int(n_cells),
            "median_runs_per_cell": float(g.size().median()),
            "median_distinct_outcomes_per_cell": float(g["best_final"].nunique().median()),
            "frac_cells_with_one_outcome": frac_identical,
            "effective_independent_observations": int(n_cells),
        })
    deg = pd.DataFrame(deg_rows)
    deg.to_csv(S.TABLES / "qc_effective_replication_by_acquisition.csv", index=False)
    say()
    say("=" * 88)
    say("EFFECTIVE REPLICATION")
    say("=" * 88)
    say(f"{'acquisition':<12}{'runs':>9}{'cells':>8}{'distinct/cell':>15}"
        f"{'cells with 1 outcome':>22}")
    for r in deg.itertuples():
        say(f"{r.acquisition:<12}{r.n_runs:>9,}{r.n_cells:>8}"
            f"{r.median_distinct_outcomes_per_cell:>15.0f}"
            f"{100 * r.frac_cells_with_one_outcome:>21.1f}%")
    say("random acquisition ignores the surrogate: its runs are replicated across the")
    say("216 representation x regressor pairs, so uncertainty for that arm must come from")
    say("the scenario-cluster bootstrap or cluster-robust SEs, never from a Wilson")
    say("interval on the raw run count.")

    tab = pd.DataFrame(checks)
    say()
    say("=" * 88)
    say("INTERNAL CONSISTENCY")
    say("=" * 88)
    for r in tab.itertuples():
        say(f"{'OK ' if r.passed else '!! '}{r.check:<52} {r.detail}")
    return tab


def main() -> int:
    """main.
    
    Notes:
        - both the master and the extra files are shard concatenations, so a run can
          appear
        - more than once; keep one copy of each (run_id, cycle)
        - ---- collapse to run level: last cycle row of each run
          --------------------------
        - full-precision outcome fields taken from the final cycle row (see BEST_SOURCE
          note)
        - error rows carry no cycle payload; confirm that before claiming a clean drop
    """
    say("=" * 88)
    say("STAGE 0 - LOAD AND QC")
    say("=" * 88)
    raw = read_master(S.MASTER_CSV)
    for _x in S.EXTRA_CSVS:
        if _x.exists():
            _e = read_master(_x)
            say(f"merged {_x.name:<28} {len(_e):>10,} cycle rows")
            raw = pd.concat([raw, _e], ignore_index=True)
    _n0 = len(raw)
    raw = raw.drop_duplicates(["run_id", "cycle"], keep="last")
    if len(raw) < _n0:
        say(f"dropped duplicate (run_id, cycle) rows      {_n0 - len(raw):>10,}")

    n_raw_rows = len(raw)
    n_raw_runs = raw["run_id"].nunique()
    say(f"distinct run_id in the raw log            {n_raw_runs:>10,}")
    say(f"cycle rows                                {n_raw_rows:>10,}")

    raw = raw.sort_values(["run_id", "cycle"], kind="stable")
    last = raw.groupby("run_id", observed=True, sort=False).tail(1).copy()
    last["best_final"] = last[BEST_SOURCE]
    last["n_cycles_completed"] = last["cycle"]
    runs_all = last[RUN_LEVEL_COLS].drop(columns=["cycle"]).reset_index(drop=True)

    is_err = runs_all["final_status"].astype(str).str.startswith("error:")
    errs = runs_all[is_err].copy()
    say()
    say("=" * 88)
    say("RUN COMPLETENESS")
    say("=" * 88)
    status_counts = (runs_all["final_status"].value_counts()
                     .rename_axis("final_status").rename("n_runs").reset_index())
    status_counts["pct_of_all_runs"] = status_counts["n_runs"] / len(runs_all)
    for r in status_counts.itertuples():
        say(f"   {str(r.final_status):<20}{r.n_runs:>10,}  {100 * r.pct_of_all_runs:6.3f} %")
    for st, exp in REFERENCE["final_status_counts"].items():
        obs = int(status_counts.loc[status_counts["final_status"] == st, "n_runs"].iloc[0])
        check(obs == exp, f"final_status count for {st}: {obs} vs expected {exp}")
        if obs != exp:
            say(f"   !! {st}: observed {obs:,} expected {exp:,}")

    say()
    say(f"dropped {len(errs)} run(s) with an error termination:")
    for r in errs.itertuples():
        say(f"   {r.run_id}   {r.final_status}   wall_s={r.wall_s}")

    keep_ids = set(runs_all.loc[~is_err, "run_id"])
    runs = runs_all[~is_err].reset_index(drop=True)
    cycles = raw[raw["run_id"].isin(keep_ids)].reset_index(drop=True)
    say(f"runs kept  {len(runs):>10,}     cycle rows kept {len(cycles):>12,}")

    err_cycles = int((~raw["run_id"].isin(keep_ids)).sum())
    say(f"cycle rows removed with them {err_cycles:>6,} "
        f"(error runs terminated before completing a cycle)")

    coverage, missing_cells, n_missing_3000 = verify_design(runs)
    sane = sanity(runs)
    cons = internal_consistency(cycles, runs)

    say()
    say("=" * 88)
    say("WRITING DERIVED VIEWS")
    say("=" * 88)
    runs.to_parquet(S.RUNS_PARQUET, index=False, compression="zstd")
    cycles.to_parquet(S.CYCLES_PARQUET, index=False, compression="zstd")
    say(f"{S.RUNS_PARQUET.relative_to(S.ROOT)}   "
        f"{len(runs):,} rows, {S.RUNS_PARQUET.stat().st_size / 1e6:.1f} MB")
    say(f"{S.CYCLES_PARQUET.relative_to(S.ROOT)} "
        f"{len(cycles):,} rows, {S.CYCLES_PARQUET.stat().st_size / 1e6:.1f} MB")

    status_counts.to_csv(S.TABLES / "qc_final_status_counts.csv", index=False)
    errs.to_csv(S.TABLES / "qc_error_runs.csv", index=False)
    sane.to_csv(S.TABLES / "qc_sanity_reference_values.csv", index=False)
    cons.to_csv(S.TABLES / "qc_internal_consistency.csv", index=False)
    coverage.to_csv(S.TABLES / "qc_design_coverage_cells.csv", index=False)

    cov_rows = []
    full_grid = int(np.prod([len(v) for v in EXPECTED.values()]))
    for col in FACTORS:
        for lvl, n in runs[col].value_counts().items():
            expected_n = full_grid // len(EXPECTED[col])
            cov_rows.append({"factor": col, "level": lvl, "n_runs": int(n),
                             "n_runs_full_grid": expected_n,
                             "coverage": n / expected_n})
    pd.DataFrame(cov_rows).to_csv(S.TABLES / "qc_design_coverage_by_level.csv", index=False)

    S.write_numbers(population="full", update={
        "qc_n_cycle_rows_raw": n_raw_rows,
        "qc_n_runs_raw": int(n_raw_runs),
        "qc_n_runs_error": int(len(errs)),
        "qc_n_runs_kept": int(len(runs)),
        "qc_n_cycle_rows_kept": int(len(cycles)),
        "qc_full_factorial_grid": full_grid,
        "qc_grid_coverage": len(runs) / full_grid,
        "qc_n_status_success": int((runs["final_status"] == "success").sum()),
        "qc_n_status_plateau": int((runs["final_status"] == "plateau").sum()),
        "qc_n_status_timeout": int((runs["final_status"] == "timeout").sum()),
        "qc_n_status_max_cycles": int((runs["final_status"] == "max_cycles").sum()),
        "success_ratio_all_acquisitions": float(runs["success"].mean()),
        "success_ratio_greedy": float(runs.loc[runs["acquisition"] == "greedy", "success"].mean()),
        "total_cpu_hours": float(runs["wall_s"].sum() / 3600.0),
        "qc_n_missing_cells": int(len(missing_cells)),
        "qc_n_missing_cells_nstart3000": int(n_missing_3000),
        "qc_frac_missing_from_nstart3000": n_missing_3000 / max(len(missing_cells), 1),
        "qc_n_runs_balanced_nstart_le1000": int((runs["n_start"] <= 1000).sum()),
    })

    (S.ROOT / "results" / "qc_report.txt").write_text("\n".join(_report) + "\n")

    say()
    say("=" * 88)
    if _problems:
        say(f"QC FAILED - {len(_problems)} problem(s):")
        for p in _problems:
            say(f"   !! {p}")
        say("=" * 88)
        return 1
    say("QC PASSED - all design counts, reference values and consistency checks match.")
    say("=" * 88)
    return 0


if __name__ == "__main__":
    code = main()
    (S.ROOT / "results" / "qc_report.txt").write_text("\n".join(_report) + "\n")
    sys.exit(code)
