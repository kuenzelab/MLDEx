#!/usr/bin/env python
# MLDEx - Corrected, label-quarantined statistics for the MAP benchmark (Part 2, JCIM)
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Corrected, label-quarantined statistics for the MAP benchmark (Part 2, JCIM).

Output filenames embed ``--label`` so corrected and legacy analyses never
collide on disk. Run, e.g.::

    python analysis/jcim_statistics.py \
        --input Results/runs_results_final.csv --label legacy_rehearsal
    # later, on corrected HPC outputs:
    python analysis/jcim_statistics.py \
        --input Results/corrected_hpc/runs_results_final.csv --label corrected_hpc_final

A label containing the substring ``legacy`` triggers a loud, on-disk warning:
those numbers are pre-correction rehearsal/planning artefacts and are NOT
publishable.

Five analyses are produced (per label):
  1. conservative success ratio   (success iff result=="success") + Wilson CI
  2. completed-only success ratio (drop open/running)             + Wilson CI
  3. scenario-cluster bootstrap   (resample dataset+nStart+nGain clusters)
  4. exact McNemar vs a reference combo (all + close competitors), Holm, Cohen h
  5. neutral fractional-win table (ties split evenly, no reference favoritism)
"""
import argparse
import math
import os
import sys
import warnings

import numpy as np
import pandas as pd

try:
    from statsmodels.stats.contingency_tables import mcnemar as _sm_mcnemar
    _HAVE_SM = True
except Exception:  # pragma: no cover - statsmodels optional
    _HAVE_SM = False

from scipy.stats import binom, norm

REFERENCE_COMBO = "prost_t5__rf"
SCENARIO_KEYS = ["dataset", "n_start", "n_gain", "run"]
CLUSTER_KEYS = ["dataset", "n_start", "n_gain"]


# --------------------------------------------------------------------------- #
# Schema handling
# --------------------------------------------------------------------------- #
def normalize_columns(df):
    """Map a runtime schema onto canonical column names (case/spelling robust)."""
    canon = {}
    lower = {c.lower(): c for c in df.columns}

    def pick(*candidates):
        for cand in candidates:
            if cand in lower:
                return lower[cand]
        return None

    mapping = {
        "result": pick("result", "outcome"),
        "status": pick("status", "run_status"),
        "dataset": pick("dataset", "data_set"),
        "model": pick("model", "regressor"),
        "embedding": pick("embedding", "representation", "repr"),
        "n_gain": pick("n_gain", "ngain"),
        "n_start": pick("n_start", "nstart"),
        "run": pick("run", "seed", "run_id_num"),
        "last_cycle": pick("last_cycle", "final_cycle", "cycle"),
    }
    for canon_name, src in mapping.items():
        if src is not None:
            canon[src] = canon_name
    out = df.rename(columns=canon).copy()

    missing = [c for c in ("result", "dataset", "model", "embedding",
                           "n_gain", "n_start", "run") if c not in out.columns]
    if missing:
        raise SystemExit(
            f"[jcim_statistics] input is missing required columns {missing}; "
            f"found {list(df.columns)}"
        )
    out["combo"] = out["embedding"].astype(str) + "__" + out["model"].astype(str)
    if "status" not in out.columns:
        out["status"] = "finished"
    return out


def add_success_flags(df):
    """Add conservative success (1/0) and an `is_open` flag."""
    res = df["result"].astype(str).str.lower()
    status = df["status"].astype(str).str.lower()
    df = df.copy()
    df["success"] = (res == "success").astype(int)
    df["is_open"] = res.isin(["open", "running"]) | status.isin(["running", "open"])
    return df


# --------------------------------------------------------------------------- #
# Statistics helpers
# --------------------------------------------------------------------------- #
def wilson_ci(successes, n, z=1.959963984540054):
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (p, max(0.0, centre - half), min(1.0, centre + half))


def cohen_h(p1, p2):
    """Cohen's h effect size for two proportions."""
    return float(2 * math.asin(math.sqrt(max(0.0, min(1.0, p1))))
                 - 2 * math.asin(math.sqrt(max(0.0, min(1.0, p2)))))


def exact_mcnemar(b, c):
    """Exact (binomial) McNemar p-value on discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    if _HAVE_SM:
        try:
            return float(_sm_mcnemar([[0, b], [c, 0]], exact=True).pvalue)
        except Exception:
            pass
    k = min(b, c)
    return float(min(1.0, 2.0 * binom.cdf(k, n, 0.5)))


def holm_correction(pvals):
    """Holm step-down adjusted p-values, preserving input order."""
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)
    if m == 0:
        return pvals
    order = np.argsort(pvals)
    adjusted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adjusted[idx] = min(1.0, running)
    return adjusted


# --------------------------------------------------------------------------- #
# Analyses
# --------------------------------------------------------------------------- #
def success_table(df, mode):
    """Per-combo success ratio + Wilson CI. mode in {conservative, completed_only}."""
    work = df if mode == "conservative" else df[~df["is_open"]]
    rows = []
    for combo, g in work.groupby("combo"):
        n = len(g)
        s = int(g["success"].sum())
        p, lo, hi = wilson_ci(s, n)
        rows.append({"combo": combo, "n_runs": n, "n_success": s,
                     "success_ratio": p, "wilson_lo": lo, "wilson_hi": hi})
    out = pd.DataFrame(rows).sort_values("success_ratio", ascending=False)
    if mode == "completed_only":
        out["n_excluded_open"] = int(df["is_open"].sum())
    return out.reset_index(drop=True)


def cluster_bootstrap(df, reps, seed):
    """Bootstrap success ratios by resampling (dataset+nStart+nGain) clusters."""
    combos = sorted(df["combo"].unique())
    df = df.copy()
    df["cluster"] = df[CLUSTER_KEYS].astype(str).agg("|".join, axis=1)
    clusters = sorted(df["cluster"].unique())
    cidx = {c: i for i, c in enumerate(clusters)}
    n_clusters = len(clusters)
    n_combos = len(combos)
    kidx = {c: i for i, c in enumerate(combos)}

    # Per (cluster, combo) success/total for both modes.
    def fill(work):
        succ = np.zeros((n_clusters, n_combos))
        tot = np.zeros((n_clusters, n_combos))
        for (cl, cm), g in work.groupby(["cluster", "combo"]):
            succ[cidx[cl], kidx[cm]] = g["success"].sum()
            tot[cidx[cl], kidx[cm]] = len(g)
        return succ, tot

    succ_c, tot_c = fill(df)
    succ_o, tot_o = fill(df[~df["is_open"]])

    rng = np.random.default_rng(seed)
    boot_c = np.empty((reps, n_combos))
    boot_o = np.empty((reps, n_combos))
    for r in range(reps):
        sample = rng.integers(0, n_clusters, size=n_clusters)
        sc, tc = succ_c[sample].sum(0), tot_c[sample].sum(0)
        so, to = succ_o[sample].sum(0), tot_o[sample].sum(0)
        boot_c[r] = np.divide(sc, tc, out=np.full(n_combos, np.nan), where=tc > 0)
        boot_o[r] = np.divide(so, to, out=np.full(n_combos, np.nan), where=to > 0)

    rows = []
    with warnings.catch_warnings():  # all-NaN slices are expected & handled
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for cm in combos:
            i = kidx[cm]
            rows.append({
                "combo": cm,
                "conservative_mean": np.nanmean(boot_c[:, i]),
                "conservative_lo": np.nanpercentile(boot_c[:, i], 2.5),
                "conservative_hi": np.nanpercentile(boot_c[:, i], 97.5),
                "completed_only_mean": np.nanmean(boot_o[:, i]),
                "completed_only_lo": np.nanpercentile(boot_o[:, i], 2.5),
                "completed_only_hi": np.nanpercentile(boot_o[:, i], 97.5),
            })
    out = pd.DataFrame(rows).sort_values("conservative_mean", ascending=False)
    out.attrs["n_clusters"] = n_clusters
    out.attrs["reps"] = reps
    return out.reset_index(drop=True)


def mcnemar_comparisons(df, reference, combos):
    """Paired exact McNemar of each combo vs the reference, across scenarios."""
    pivot = (df.groupby(SCENARIO_KEYS + ["combo"])["success"].max()
               .unstack("combo"))
    if reference not in pivot.columns:
        return None
    ref = pivot[reference]
    rows = []
    for cm in combos:
        if cm == reference or cm not in pivot.columns:
            continue
        paired = pd.concat([ref, pivot[cm]], axis=1, keys=["ref", "other"]).dropna()
        if paired.empty:
            continue
        b = int(((paired["ref"] == 1) & (paired["other"] == 0)).sum())  # ref wins
        c = int(((paired["ref"] == 0) & (paired["other"] == 1)).sum())  # other wins
        n_pairs = len(paired)
        p_ref = paired["ref"].mean()
        p_other = paired["other"].mean()
        rows.append({
            "reference": reference, "combo": cm, "n_pairs": n_pairs,
            "ref_only_success": b, "combo_only_success": c,
            "ref_success_ratio": p_ref, "combo_success_ratio": p_other,
            "p_value": exact_mcnemar(b, c), "cohen_h": cohen_h(p_other, p_ref),
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = holm_correction(out["p_value"].values)
        out = out.sort_values("p_value").reset_index(drop=True)
    return out


def neutral_winner_table(df, combos):
    """Fractional-win table: ties split evenly across all winners (no favoritism)."""
    pivot = (df.groupby(SCENARIO_KEYS + ["combo"])["success"].max()
               .unstack("combo"))
    frac = {c: 0.0 for c in combos}
    present = {c: 0 for c in combos}
    for _, scenario in pivot.iterrows():
        avail = scenario.dropna()
        for c in avail.index:
            present[c] += 1
        winners = avail[avail == avail.max()].index
        if avail.max() <= 0 or len(winners) == 0:
            continue  # no success in this scenario -> no winner credit
        share = 1.0 / len(winners)
        for w in winners:
            frac[w] += share
    rows = [{"combo": c, "fractional_wins": frac[c],
             "scenarios_present": present[c],
             "win_rate": (frac[c] / present[c]) if present[c] else float("nan")}
            for c in combos]
    return (pd.DataFrame(rows).sort_values("fractional_wins", ascending=False)
            .reset_index(drop=True))


# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="runs_results_final.csv path")
    ap.add_argument("--label", required=True, help="output label (quarantines files)")
    ap.add_argument("--outdir", default="analysis/output")
    ap.add_argument("--reference", default=REFERENCE_COMBO)
    ap.add_argument("--bootstrap-reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--close-delta", type=float, default=0.05,
                    help="success-ratio band (vs reference) defining close competitors")
    args = ap.parse_args(argv)

    if not os.path.exists(args.input):
        raise SystemExit(f"[jcim_statistics] input not found: {args.input}")
    os.makedirs(args.outdir, exist_ok=True)

    is_legacy = "legacy" in args.label.lower()
    if is_legacy:
        msg = ("WARNING: computed from legacy pre-correction outputs. "
               "Not publishable. Rehearsal/planning only.")
        print("!" * 78 + f"\n{msg}\n" + "!" * 78)
        with open(os.path.join(args.outdir, f"{args.label}_analysis_warning.txt"), "w") as f:
            f.write(msg + "\n")

    df = normalize_columns(pd.read_csv(args.input))
    df = add_success_flags(df)
    print(f"[jcim_statistics] {len(df)} rows, {df['combo'].nunique()} combos, "
          f"{int(df['is_open'].sum())} open/running rows")

    def out_path(name):
        return os.path.join(args.outdir, f"{args.label}_{name}.csv")

    conservative = success_table(df, "conservative")
    conservative.to_csv(out_path("success_conservative"), index=False)

    completed = success_table(df, "completed_only")
    completed.to_csv(out_path("success_completed_only"), index=False)

    boot = cluster_bootstrap(df, args.bootstrap_reps, args.seed)
    boot.to_csv(out_path("cluster_bootstrap_combo"), index=False)

    combos = sorted(df["combo"].unique())
    mcnemar_all = mcnemar_comparisons(df, args.reference, combos)
    if mcnemar_all is None:
        print(f"[jcim_statistics] reference '{args.reference}' absent; McNemar skipped")
        pd.DataFrame([{"note": f"reference {args.reference} absent"}]).to_csv(
            out_path("mcnemar_all_comparisons"), index=False)
        pd.DataFrame([{"note": f"reference {args.reference} absent"}]).to_csv(
            out_path("mcnemar_close_competitors"), index=False)
    else:
        mcnemar_all.to_csv(out_path("mcnemar_all_comparisons"), index=False)
        # close competitors: combos whose conservative ratio is within close-delta
        # of the reference's ratio (the genuinely competitive subset).
        ref_ratio = conservative.set_index("combo")["success_ratio"].get(args.reference, float("nan"))
        close = conservative[
            (conservative["combo"] != args.reference)
            & ((conservative["success_ratio"] - ref_ratio).abs() <= args.close_delta)
        ]["combo"].tolist()
        sub = mcnemar_all[mcnemar_all["combo"].isin(close)].copy()
        if not sub.empty:
            sub["p_holm"] = holm_correction(sub["p_value"].values)
        sub.to_csv(out_path("mcnemar_close_competitors"), index=False)
        print(f"[jcim_statistics] reference {args.reference} ratio={ref_ratio:.3f}; "
              f"{len(close)} close competitors (|Δ|<={args.close_delta})")

    winners = neutral_winner_table(df, combos)
    winners.to_csv(out_path("winner_table_neutral_ties"), index=False)

    print(f"[jcim_statistics] wrote 6 tables to {args.outdir}/ with label '{args.label}'")
    print(conservative.head(5).to_string(index=False))
    if is_legacy:
        print("\nREMINDER: '%s' is REHEARSAL ONLY — not publishable." % args.label)
    return 0


if __name__ == "__main__":
    sys.exit(main())
