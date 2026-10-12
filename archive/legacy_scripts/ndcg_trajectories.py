# MLDEx - DEPRECATED compatibility wrapper for the renamed Phase 3 trajectory analysis
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""DEPRECATED compatibility wrapper for the renamed Phase 3 trajectory analysis.

Renamed to ``analysis.inference_spearman_trajectories`` because legacy per-cycle
NDCG is NA; the honest metric is inference-pool Spearman. Re-exported here so old
imports keep working.
"""
import warnings as _warnings

from analysis.inference_spearman_trajectories import (  # noqa: F401
    COLUMNS,
    FALLBACK_METRIC,
    METRIC,
    OUT_DIR,
    RESULTS_DIR,
    TOP_COMBOS,
    build_figure,
    collect_trajectories,
    load_performance_csv,
    main,
)

_warnings.warn(
    "analysis.ndcg_trajectories is deprecated; use "
    "analysis.inference_spearman_trajectories (legacy NDCG is NA).",
    DeprecationWarning,
    stacklevel=2,
)


if __name__ == "__main__":
    main()
