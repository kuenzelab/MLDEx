#!/usr/bin/env bash
# MLDEx - Reduce per-cycle campaign logs to one row per campaign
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
IN="${1:-$ROOT/results/analysis_input}"
OUT="${2:-$ROOT/results/derived/mldex_runs.parquet}"

export MLDEX_DATA_DIR="${MLDEX_DATA_DIR:-$ROOT/data/libraries}"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

# The reducer reads $IN/historical/mldex_master*.csv and $IN/leipzig/mldex_remaining.shard*.csv
# -- the two naming conventions the campaign produced. It needs the libraries as well as the
# logs, because the primary endpoint is a per-library percentile recomputed from the data.
[[ -d "$IN" ]] || { echo "[reduce] $IN does not exist" >&2; exit 1; }

mkdir -p "$(dirname "$OUT")"
exec python "$ROOT/tools/mldex_reduce.py" --in "$IN" --out "$OUT" \
    --n-jobs "${MLDEX_JOBS:-16}"
