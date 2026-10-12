# MLDEx - Compute estimate for the expansion
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Compute estimate for the expansion.

Estimates on this project have been wrong before, always in the same direction and always
for the same reason: a mean taken over completed work when the grid runs cheap cells first,
so every extrapolation understated the remainder. Per-model, per-library-size timings are
used here instead of a global mean, and the tuning multiplier is measured rather than
assumed.

Three inputs, all measured:

1. **Per-(library, regressor) wall time** from the published 145,148-run corpus. That corpus
   ran `hpo_every=5` with a flat 20 Optuna trials, which is the baseline the multiplier is
   applied to.
2. **Cost scaling with library size.** Fitted log-log across the four published libraries.
   The 16 span 2,638 to 536,962 variants against the published 9,735 to 167,372, so both
   ends are extrapolations and are reported as such.
3. **The equalised-tuning multiplier**, per regressor: the trial count rises from a flat 20
   to max(20, 10 x hyperparameters), and only the HPO portion of a run scales with it. The
   HPO share is measured per regressor, so a model whose runtime is dominated by scoring the
   pool is not charged as though tuning were all of it.

What is NOT included, and would be additional: one-off encoding of 16 libraries x the
learned representations (GPU, per library-representation pair, not per run), and any
re-runs. Encoding is priced separately because it amortises across the whole grid.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def measured_hpo_multipliers(path: Path | None) -> dict:
    """Per-regressor run-level multiplier from flat-20 to the equalised allocation.

    Falls back to a trials-ratio bound when no measurement is supplied. That bound is an
    OVER-estimate: it charges the whole run as though it were tuning, when in the measured
    cases the HPO share ranges from about 40% to over 90% depending on the model.
    """
    if path and path.exists():
        d = json.loads(path.read_text())
        if d:
            return d
    sys.path.insert(0, str(ROOT / "src"))
    from mldex.simulation.hpo import trials_for
    return {m: max(1.0, trials_for(m) / 20.0)
            for m in ("ridge", "elastic_net", "svr", "rf", "lightgbm", "xgboost",
                      "gaussian_process", "mlp", "linear")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", default=str(ROOT.parent / "MAP" / "results" / "derived"
                                          / "runs.parquet"))
    ap.add_argument("--covariates", default=str(ROOT / "tables"
                                                / "landscape_covariates.csv"))
    ap.add_argument("--hpo-multipliers", default=str(ROOT / "tables"
                                                     / "hpo_multipliers.json"))
    ap.add_argument("--cores", type=int, nargs="*", default=[128, 512, 2048])
    args = ap.parse_args()

    r = pd.read_parquet(args.runs)
    r = r[r["n_start"] <= 1000]
    per = (r.groupby(["dataset", "model"], observed=True)
             .agg(mean_s=("wall_s", "mean"), n=("run_id", "size"),
                  size=("n_library", "max")).reset_index())

    # cost ~ size^b, fitted per regressor across the published libraries
    fits = {}
    for m, g in per.groupby("model", observed=True):
        if len(g) < 3:
            continue
        b, a = np.polyfit(np.log10(g["size"]), np.log10(g["mean_s"]), 1)
        fits[m] = (a, b)
    print(f"cost ~ size^b fitted per regressor on {per['dataset'].nunique()} libraries; "
          f"median b = {np.median([b for _, b in fits.values()]):.2f}")

    cov = pd.read_csv(args.covariates)[["library", "size"]]
    mult = measured_hpo_multipliers(Path(args.hpo_multipliers))
    print(f"tuning multipliers: "
          + ", ".join(f"{k} {v:.2f}x" for k, v in sorted(mult.items())))

    grid = yaml.safe_load((ROOT / "config" / "factors.yaml").read_text())["design"]
    n_repr = grid["representations"]
    cells_per_lib_model = (len(grid["n_start"]) * len(grid["n_gain"])
                           * len(grid["acquisitions"]) * len(grid["seeds"]) * n_repr)

    rows = []
    for _, lib in cov.iterrows():
        for m, (a, b) in fits.items():
            s = 10 ** (a + b * np.log10(lib["size"]))
            rows.append({"library": lib["library"], "model": m,
                         "runs": cells_per_lib_model,
                         "flat_h": cells_per_lib_model * s / 3600.0,
                         "equalised_h": cells_per_lib_model * s * mult.get(m, 1.0) / 3600.0})
    est = pd.DataFrame(rows)
    est.to_csv(ROOT / "tables" / "campaign_estimate.csv", index=False)

    tot_runs = int(est["runs"].sum())
    flat, eq = est["flat_h"].sum(), est["equalised_h"].sum()
    print(f"\nruns: {tot_runs:,}")
    print(f"flat-20 tuning      : {flat:11,.0f} CPU-hours  ({flat/24:,.0f} CPU-days)")
    print(f"equalised tuning    : {eq:11,.0f} CPU-hours  ({eq/24:,.0f} CPU-days)"
          f"   [{eq/flat:.2f}x]")
    for c in args.cores:
        print(f"    {c:5d} cores -> {eq/c/24:6.1f} days wall")

    print("\nby regressor (equalised, CPU-hours):")
    print(est.groupby("model")["equalised_h"].sum().sort_values(ascending=False)
             .round(0).to_string())
    print("\ntop libraries by cost (equalised, CPU-hours):")
    print(est.groupby("library")["equalised_h"].sum().sort_values(ascending=False)
             .head(6).round(0).to_string())
    print(f"\nwrote {ROOT / 'tables' / 'campaign_estimate.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
