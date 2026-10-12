#!/usr/bin/env bash
# MLDEx - Run a campaign grid, locally or as one shard of a cluster array
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GRID="${1:-$ROOT/config/campaign_mldex16_nongp.json}"
OUT="${2:-$ROOT/results/campaign/mldex_master.csv}"

export MLDEX_DATA_DIR="${MLDEX_DATA_DIR:-$ROOT/data/libraries}"
export MLDEX_PDB_DIR="${MLDEX_PDB_DIR:-$ROOT/data/structures}"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

mkdir -p "$(dirname "$OUT")"

# Report what this environment can actually run before spending anything. Representations
# whose dependencies are missing are SKIPPED, not failed, so a campaign started without the
# check quietly returns a smaller design than the grid describes.
python -m mldex.run.campaign --grid "$GRID" --preflight

# The published corpus is 516,096 designed scenarios and cost ~650,000 CPU-hours. Nobody
# should start it by accident, so a grid that large asks first unless MLDEX_YES is set.
N=$(python -m mldex.run.campaign --grid "$GRID" --estimate | tail -5 | head -1 || true)
echo "[campaign] $N"
if [[ "${MLDEX_YES:-0}" != "1" ]]; then
    read -r -p "[campaign] proceed? [y/N] " reply
    [[ "$reply" == [yY]* ]] || { echo "[campaign] aborted"; exit 1; }
fi

# --shard i/K splits the grid across workers, each writing its own CSV; --time-budget-s makes
# a worker stop cleanly and exit 75, meaning "not finished, run me again". That is all a
# batch scheduler needs, and it is how the published corpus was produced. No submission
# scripts ship with this repository: the ones used were specific to two particular clusters.
# See docs/06-running-campaigns.md.
exec python -m mldex.run.campaign \
    --grid "$GRID" --out "$OUT" \
    --n-jobs "${MLDEX_JOBS:--1}" \
    --n-cycles "${MLDEX_CYCLES:-40}" \
    ${MLDEX_SHARD:+--shard "$MLDEX_SHARD"} \
    ${MLDEX_TIME_BUDGET_S:+--time-budget-s "$MLDEX_TIME_BUDGET_S"}
