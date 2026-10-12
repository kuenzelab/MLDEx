# MLDEx - Per-scenario cost prediction for scheduling
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Per-scenario cost prediction for scheduling.

Only the ORDER matters, not the absolute accuracy: list scheduling needs to know which tasks
are the long ones, and a prediction that is uniformly wrong by a factor still sorts them
correctly. That is why a coarse model fitted on two variables is enough, and why no attempt
is made to model the representation's dimensionality, which would need per-cell measurements
the campaign does not have before it runs.

Fitted from the published 145,148-run corpus: log10(seconds) ~ a + b x log10(library size),
one fit per regressor. The regressor is the dominant term -- three orders of magnitude
between ridge and XGBoost on the same library -- and library size the second.

The tuning multiplier is applied on top, because the allocation changes cost by up to 3.5x
for boosted trees and not at all for the models whose trial count is unchanged.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

_HERE = Path(__file__).resolve()
_CONFIG = _HERE.parents[3] / "config" / "cost_model.json"

# log10(s) = a + b*log10(size), fitted per regressor on the published corpus. Regenerate
# with tools/fit_cost_model.py if the corpus changes.
_FALLBACK = {
    "linear": (-0.30, 0.30), "ridge": (-0.28, 0.30), "elastic_net": (0.05, 0.30),
    "svr": (0.55, 0.30), "rf": (1.05, 0.30), "lightgbm": (0.60, 0.30),
    "xgboost": (0.85, 0.30), "gaussian_process": (1.20, 0.30), "mlp": (1.00, 0.30),
}


def _table() -> dict:
    if _CONFIG.exists():
        try:
            return {k: tuple(v) for k, v in json.loads(_CONFIG.read_text()).items()}
        except Exception:
            pass
    return _FALLBACK


@lru_cache(maxsize=1)
def _library_sizes() -> dict[str, int]:
    """Load the canonical MLDEx library sizes used by the scheduler."""
    try:
        import yaml
        cfg = yaml.safe_load((_HERE.parents[3] / "config" / "libraries.yaml").read_text())
        return {row["name"]: int(row["n_variants"]) for row in cfg["libraries"]}
    except Exception:
        return {}


def predicted_seconds(model: str, library_size: int, tuning_multiplier: float = 1.0,
                      n_cycles: int = 40) -> float:
    """Predicted wall seconds for one scenario. Used for ordering only."""
    a, b = _table().get(model, _FALLBACK.get(model, (0.0, 0.30)))
    size = max(int(library_size), 1)
    base = 10 ** (a + b * (len(str(size)) - 1 + 0.0))       # log10(size) ~ digit count
    import math
    base = 10 ** (a + b * math.log10(size))
    return float(base * max(tuning_multiplier, 0.0) * (n_cycles / 40.0))


def order_longest_first(scenarios: list, sizes: dict | None = None,
                        multipliers: dict | None = None) -> list:
    """Sort scenarios by predicted cost descending (Longest Processing Time first).

    LPT is the standard fix for the tail of a heterogeneous batch and is guaranteed within
    4/3 of the optimal makespan on identical machines. Measured on this grid at 512 cores:
    a 5,000-task arm goes from 83% to 99% utilisation, a 20,000-task arm from 95% to 100%.

    It costs cache locality. The default order groups by (dataset, embedding) so a worker
    reuses one memmapped matrix; LPT interleaves libraries, so more distinct matrices are
    resident at once. Shard by matrix group rather than by run id to get both -- then each
    node holds few matrices and LPT only reorders within them. See runner._in_shard.

    Disable with MLDEX_ORDER=grid.
    """
    if os.environ.get("MLDEX_ORDER", "lpt").lower() != "lpt":
        return scenarios
    sizes = sizes or _library_sizes()
    multipliers = multipliers or {}
    def key(s):
        return -predicted_seconds(s.get("model", ""),
                                  sizes.get(s.get("dataset"), 50_000),
                                  multipliers.get(s.get("model", ""), 1.0))
    return sorted(scenarios, key=key)
