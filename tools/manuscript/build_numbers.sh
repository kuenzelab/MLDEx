#!/usr/bin/env bash
# MLDEx - Regenerate every result quantity the manuscript cites, as LaTeX macros
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUNS="${MLDEX_RUNS:-$ROOT/results/derived/mldex_runs.parquet}"
FINAL="${MLDEX_FINAL:-$ROOT/results/derived/final}"
PATIENCE="${MLDEX_PATIENCE:-$ROOT/results/analysis_input/patience}"
TEX="${1:-$ROOT/manuscript/shared}"

export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
cd "$ROOT"
mkdir -p "$TEX"

# No result in the manuscript is typed by hand. One tool writes numbers.tex and two others
# extend it, each rewriting its own delimited block, so the order below matters and running
# it twice is safe. A macro added to numbers.tex by hand disappears at the next run without
# warning: if the text needs a quantity, add it to a generator.
python tools/manuscript/mldex_inject_numbers.py   --in "$FINAL" --out "$TEX"
python tools/mldex_revision_numbers.py --runs "$RUNS" --final "$FINAL" --out "$TEX"
[[ -d "$PATIENCE" ]] && python tools/mldex_patience.py --patience "$PATIENCE" \
    --runs "$RUNS" --out "$FINAL" --tex "$TEX"

echo "[numbers] $(grep -c newcommand "$TEX/numbers.tex") macros -> $TEX/numbers.tex"
