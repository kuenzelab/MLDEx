#!/usr/bin/env bash
# MLDEx - Run eight campaigns on one library, end to end, in a few minutes on a laptop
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
OUT="${1:-$ROOT/results/demo/demo.csv}"

export MLDEX_DATA_DIR="${MLDEX_DATA_DIR:-$ROOT/data/libraries}"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

if [[ ! -f "$MLDEX_DATA_DIR/YAP1.csv" ]]; then
    echo "[demo] $MLDEX_DATA_DIR/YAP1.csv is missing -- run scripts/01_get_data.sh first" >&2
    exit 1
fi

mkdir -p "$(dirname "$OUT")"
python -m mldex.run.campaign --grid "$ROOT/config/campaign_demo.json" \
    --out "$OUT" --n-jobs "${MLDEX_JOBS:-4}" --n-cycles "${MLDEX_CYCLES:-6}"

python -m mldex.run.campaign --out "$OUT" --summarize

cat <<MSG

[demo] 8 campaigns written to $OUT.

The demo is a shape check, not a result: one library, two cheap representations, two
regressors, one seed. Expect greedy acquisition to find the target and random not to.
The published corpus is 557,143 campaigns; see docs/09-reproducing-the-results.md.
MSG
