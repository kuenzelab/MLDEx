#!/usr/bin/env python3
# MLDEx - C6. Is the uncertainty that expected improvement consumes actually calibrated?
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""C6. Is the uncertainty that expected improvement consumes actually calibrated?

Expected improvement and its relatives need a per-candidate standard deviation, and this
study obtains one three ways depending on the regressor: a posterior standard deviation where
the model has one, per-tree variance for forests, and otherwise a bootstrap ensemble of at
most ten members. The third covers most of the regressor set, and ten members is a small
number to estimate a spread from. If that spread is systematically too narrow, expected
improvement is being fed overconfident uncertainty and its behaviour relative to greedy is
partly an artefact of the surrogate rather than of the policy.

The manuscript reports an acquisition result -- expected improvement beats greedy on PHOT and
loses elsewhere -- so this is load-bearing rather than decorative.

Calibration is measured the only way that means anything: predictive-interval coverage on
variants the model has not seen. For each (library, regressor) cell a training set is drawn,
the same _fit_predict the campaigns use is called, and the fraction of held-out true scores
falling inside the nominal 50%, 80% and 95% intervals is recorded. A well-calibrated
surrogate returns those fractions; a narrow one returns less.

Coverage is reported per uncertainty source, because the three are different estimators and
averaging them would hide exactly the comparison of interest.

Deliberately small: a calibration curve does not need the full design, and this runs
alongside other work.

No new campaigns. Reads the cached encodings.

Notes:
    - style.py imports matplotlib, which the MLDEx campaign environment does not carry --
      that
    - environment is for simulation, and analysis runs elsewhere. This script calls
      campaign
    - code (_fit_predict) and so must be runnable inside it, so the two constants it
      needs are
    - one cheap representation per library keeps this to minutes; calibration is a
      property of
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / "results" / "tables"
DATASET_ORDER = ["GFP", "YAP1", "RASK", "PHOT"]

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(20260810)
LEVELS = [0.50, 0.80, 0.95]
N_TRAIN, N_TEST, N_REP = 500, 2000, 3
EMB = "site:georgiev"
MODELS = ["ridge", "linear", "elastic_net", "svr", "rf", "gaussian_process"]


def main() -> None:
    sys.path.insert(0, str(ROOT))
    from mldex.simulation.data import encode_cached
    from mldex.simulation.mlde import _fit_predict, _uncertainty_source
    import mldex.simulation.regressors as R

    rows = []
    for ds in DATASET_ORDER:
        try:
            _, X, y, _ = encode_cached(ds, EMB, verbose=False)
        except Exception as e:
            print(f"  skip {ds}: {type(e).__name__}")
            continue
        X = np.asarray(X, float)
        for model in MODELS:
            src = _uncertainty_source(model, "ei")
            for rep in range(N_REP):
                idx = RNG.permutation(len(y))
                tr, te = idx[:N_TRAIN], idx[N_TRAIN:N_TRAIN + N_TEST]
                try:
                    mu, sd = _fit_predict(model, X[tr], y[tr], X[te], True,
                                          np.random.default_rng(rep), 10)
                except Exception as e:
                    print(f"  {ds} {model} failed: {type(e).__name__}")
                    break
                sd = np.asarray(sd, float)
                if not np.isfinite(sd).all() or sd.max() <= 0:
                    rows.append({"dataset": ds, "model": model, "source": src, "rep": rep,
                                 "degenerate": True, **{f"cov{int(100*l)}": np.nan
                                                        for l in LEVELS},
                                 "median_sd": float(np.nanmedian(sd)),
                                 "rmse": float(np.sqrt(np.mean((y[te] - mu) ** 2)))})
                    continue
                err = y[te] - mu
                out = {"dataset": ds, "model": model, "source": src, "rep": rep,
                       "degenerate": False,
                       "median_sd": float(np.median(sd)),
                       "rmse": float(np.sqrt(np.mean(err ** 2)))}
                for l in LEVELS:
                    z = norm.ppf(0.5 + l / 2)
                    out[f"cov{int(100 * l)}"] = float(np.mean(np.abs(err) <= z * sd))
                rows.append(out)
        print(f"  {ds} done", flush=True)

    D = pd.DataFrame(rows)
    if D.empty:
        print("no cells evaluated")
        return
    D.to_csv(T / "uncertainty_calibration_raw.csv", index=False)

    print("\n  nominal coverage vs observed, by uncertainty source")
    g = (D[~D["degenerate"]].groupby("source")[[f"cov{int(100*l)}" for l in LEVELS]]
         .mean() * 100)
    print(f"  {'source':14s} " + "  ".join(f"nom {int(100*l)}%" for l in LEVELS))
    for src, r in g.iterrows():
        print(f"  {src:14s} " + "  ".join(f"{r[f'cov{int(100*l)}']:7.1f}" for l in LEVELS))

    print("\n  per (library, regressor), 95% nominal")
    p = (D[~D["degenerate"]].pivot_table(index="model", columns="dataset",
                                         values="cov95", aggfunc="mean") * 100)
    print(p.round(1).to_string())

    boot = D[(D["source"] == "bootstrap") & (~D["degenerate"])]
    out = {"n_cells": int(len(D)),
           "n_degenerate": int(D["degenerate"].sum()),
           "bootstrap_cov95": round(100 * float(boot["cov95"].mean()), 1),
           "bootstrap_cov80": round(100 * float(boot["cov80"].mean()), 1),
           "bootstrap_cov50": round(100 * float(boot["cov50"].mean()), 1),
           "by_source": {k: {c: round(float(v[c]), 1) for c in g.columns}
                         for k, v in g.iterrows()}}
    (T / "uncertainty_calibration.json").write_text(json.dumps(out, indent=2, sort_keys=True))
    print(f"\nwrote 1 table + uncertainty_calibration.json")


if __name__ == "__main__":
    main()
