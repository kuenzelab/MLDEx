# mldex — a fast, extensible re-implementation of the MLDEx MLDE benchmark
# campaign engine module -> used by mldex.simulation.runner
#
# Author: Raj
# License: MIT
"""mldex — a fast, extensible re-implementation of the MLDEx MLDE benchmark.

Design goals vs the original benchmark (Code/12_*):
  * Speed: encode each library ONCE and cache it (no per-cycle re-encoding);
    fixed fast hyperparameters by default (optional periodic HPO, not per-cycle);
    embarrassingly parallel across runs (one single-thread job per core).
  * Extensibility: pluggable registries for EMBEDDINGS, REGRESSORS, and
    ACQUISITION functions — add a new method in one place.
  * MLDE-aware: native predictive uncertainty (GP / ensemble / tree variance),
    ranking metrics (NDCG@k, top-k recall) logged every cycle.

Public API:
    from mldex import run_mlde, EMBEDDINGS, REGRESSORS, ACQUISITIONS
"""
from .embeddings import EMBEDDINGS, register_embedding
from .regressors import REGRESSORS, register_regressor
from .acquisition import ACQUISITIONS, register_acquisition
from .mlde import run_mlde, MLDEConfig

__all__ = [
    "EMBEDDINGS", "REGRESSORS", "ACQUISITIONS",
    "register_embedding", "register_regressor", "register_acquisition",
    "run_mlde", "MLDEConfig",
]
