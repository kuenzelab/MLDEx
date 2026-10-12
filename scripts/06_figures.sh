#!/usr/bin/env bash
# MLDEx - Every figure in the paper, as PDF and 600 dpi PNG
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
RUNS="${MLDEX_RUNS:-$ROOT/results/derived/mldex_runs.parquet}"
OUT="${1:-$ROOT/figures}"

export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
cd "$ROOT"
[[ -d results/derived/final ]] || {
    echo "[figures] results/derived/final missing -- run scripts/05_tables.sh" >&2; exit 1; }

# The main and supplementary figures read only the derived CSVs, so they need matplotlib but
# not the run log. The three full-matrix supplementary panels are the exception: they are a
# representation x landscape grid per regressor and are built from the run log directly.
echo "[figures] 1/4 main text and supplementary"
python tools/mldex_final_figures.py

echo "[figures] 2/4 patience-free arm and grouping sensitivity"
python tools/mldex_patience_figure.py
python tools/mldex_group_figure.py

echo "[figures] 3/4 full representation x landscape matrices"
python tools/mldex_full_matrix_figure.py --runs "$RUNS"

echo "[figures] 4/4 export, numbered as they appear in the paper"
python tools/export_figures.py --root "$ROOT" --out "$OUT"

echo "[figures] done -> $OUT"
