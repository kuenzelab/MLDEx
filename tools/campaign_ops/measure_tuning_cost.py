# MLDEx - Cost of the equalised tuning protocol, measured rather than modelled
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Cost of the equalised tuning protocol, measured rather than modelled.

The naive model is `1 + share x (trials_ratio - 1)`: only the HPO portion of a run scales
with the trial count. That model is worth checking rather than trusting, because a larger
trial budget can also change WHICH hyperparameters win, and a costlier winner is then paid
for on every remaining cycle. Timing the whole run under both protocols captures that;
the share model does not.

Two disciplines matter here and the first attempt at this measurement violated both.

*Run one thing at a time.* The first pass ran two timing scripts concurrently on the same
box. The contended results were not merely noisy but impossible -- lightgbm came out at 99x
and xgboost at 0.27x, the latter meaning the larger trial budget finished faster. Anything
sharing the machine with the thing being timed invalidates the measurement.

*Take the minimum of repeats, not the mean.* Wall-clock timing has a hard floor and a long
right tail: the fastest observed run is the one least contaminated by whatever else the
kernel was doing, while a mean drags the estimate towards the contamination.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mldex.simulation.hpo import trials_for                    # noqa: E402
from mldex.simulation.mlde import MLDEConfig, run_mlde         # noqa: E402

MODELS = ["ridge", "elastic_net", "gaussian_process", "mlp",
          "svr", "rf", "lightgbm", "xgboost"]


def _timed(X, y, ddg, model: str, cycles: int, **kw) -> float:
    cfg = MLDEConfig(n_start=200, n_gain=100, seed=42, model=model,
                     acquisition="greedy", n_cycles=cycles, **kw)
    t0 = time.time()
    run_mlde(X, y, ddg, cfg)
    return time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--library", default="STAB1")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--cycles", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--per-hyperparameter", type=int, default=10)
    ap.add_argument("--min-trials", type=int, default=20)
    ap.add_argument("--out", default=str(ROOT / "tables" / "hpo_multipliers.json"))
    args = ap.parse_args()

    data = Path(__import__("os").environ.get("MLDEX_DATA_DIR", ROOT / "data" / "libraries"))
    df = pd.read_csv(data / f"{args.library}.csv")
    col = next(c for c in ("Norm_Score_1", "DMS_score", "DMS_Score") if c in df.columns)
    y = df[col].to_numpy(float)
    y = (y - y.min()) / (y.max() - y.min())
    rng = np.random.default_rng(0)
    X = rng.normal(size=(len(y), args.dim)).astype(np.float32)
    ddg = np.zeros(len(y))

    print(f"{args.library}: n={len(y)}, d={args.dim}, {args.cycles} cycles, "
          f"min of {args.repeats}", flush=True)
    print(f"{'model':18s} {'flat20':>9s} {'equalised':>10s} {'trials':>7s} {'mult':>7s}",
          flush=True)

    out = {"linear": 1.0}
    for m in MODELS:
        flat = min(_timed(X, y, ddg, m, args.cycles, hpo_every=5,
                          hpo_mode="flat", hpo_trials=20) for _ in range(args.repeats))
        eq = min(_timed(X, y, ddg, m, args.cycles, hpo_every=5,
                        hpo_mode="per_search_space",
                        hpo_trials_per_hyperparameter=args.per_hyperparameter,
                        hpo_trials_min=args.min_trials) for _ in range(args.repeats))
        n = trials_for(m, per_hyperparameter=args.per_hyperparameter,
                       minimum=args.min_trials)
        # Identical trial counts cannot cost more or less in expectation; anything away
        # from 1.0 there is timing noise, and crediting a saving understates the campaign.
        out[m] = 1.0 if n in (0, 20) else round(eq / max(flat, 1e-9), 3)
        print(f"{m:18s} {flat:8.1f}s {eq:9.1f}s {n:7d} {out[m]:6.2f}x", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {args.out}", flush=True)
    print("MEASUREMENT_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
