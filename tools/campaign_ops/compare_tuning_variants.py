# MLDEx - Decision table for the tuning allocation
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Decision table for the tuning allocation.

Cost alone cannot choose the allocation, because the allocation exists to remove an
inequality rather than to spend compute. A variant that is cheap and leaves the levels as
unequally searched as the published corpus has bought nothing; the pre-registration's whole
argument for equalising is that unequal search inflates the between-regressor spread, which
is the direction that manufactures the regressor-versus-representation contrast.

So both axes are reported together:

*Residual inequality* = max over regressors of (trials / hyperparameters), divided by the
min. The published corpus sits at 6.0x. A rule that leaves it at 4.0x has changed the number
without changing the situation.

*Cost* = CPU-hours over the full 580,608-run grid, using per-regressor multipliers MEASURED
under each allocation rather than derived from the trial ratio -- necessary because a larger
budget can also select a costlier model, which lightgbm does and rf does not.

The floor matters as much as the per-hyperparameter rate, and that is easy to miss: at five
trials per hyperparameter with a floor of twenty, the floor binds for seven of the nine
regressors and the rule barely applies.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mldex.simulation.hpo import n_hyperparameters   # noqa: E402

MODELS = ["linear", "ridge", "gaussian_process", "elastic_net", "mlp",
          "svr", "rf", "lightgbm", "xgboost"]


def allocation(per: int, minimum: int) -> dict:
    return {m: (0 if n_hyperparameters(m) == 0
                else max(minimum, per * n_hyperparameters(m))) for m in MODELS}


def inequality(alloc: dict) -> float:
    r = [alloc[m] / n_hyperparameters(m) for m in MODELS if n_hyperparameters(m) > 0]
    return max(r) / min(r)


def cost(mult_path: Path) -> float:
    out = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "estimate_campaign.py"),
         "--hpo-multipliers", str(mult_path)],
        capture_output=True, text=True, cwd=ROOT)
    for line in out.stdout.splitlines():
        if line.startswith("equalised tuning"):
            return float(line.split(":")[1].split("CPU")[0].strip().replace(",", ""))
    raise SystemExit(f"could not parse estimate for {mult_path}:\n{out.stdout}{out.stderr}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--variants", nargs="*", default=[
        "10:20:tables/hpo_multipliers.json",
        "5:20:tables/hpo_multipliers_5hp_min20.json",
        "5:10:tables/hpo_multipliers_5hp_min10.json",
    ], help="per:min:multiplier_json")
    args = ap.parse_args()

    flat = {m: 1.0 for m in MODELS}
    flat_path = ROOT / "tables" / "_flat.json"
    flat_path.write_text(json.dumps(flat))
    base = cost(flat_path)
    flat_alloc = {m: (0 if n_hyperparameters(m) == 0 else 20) for m in MODELS}

    print(f"{'allocation':22s} {'trials':>26s} {'inequality':>11s} "
          f"{'CPU-hours':>11s} {'vs flat':>8s} {'512 cores':>10s}")
    rows = [("flat 20 (published)", flat_alloc, base)]
    for v in args.variants:
        per, mn, path = v.split(":", 2)
        p = ROOT / path
        if not p.exists():
            print(f"  [skip] {path} not measured yet")
            continue
        rows.append((f"{per}/hp, floor {mn}", allocation(int(per), int(mn)), cost(p)))

    for name, alloc, h in rows:
        tr = ",".join(str(alloc[m]) for m in MODELS if n_hyperparameters(m) > 0)
        print(f"  {name:20s} {tr:>26s} {inequality(alloc):9.1f}x "
              f"{h:11,.0f} {h/base:7.2f}x {h/512/24:9.1f}d")
    flat_path.unlink(missing_ok=True)
    print("\ntrials listed for: ridge, GP, elastic_net, mlp, svr, rf, lightgbm, xgboost")
    print("inequality = max(trials/hyperparameters) / min(...); published corpus = 6.0x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
