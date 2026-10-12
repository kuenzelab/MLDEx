#!/usr/bin/env bash
# MLDEx - PHOT-focused extension of the epsilon-greedy control
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY=/opt/anaconda3/bin/python3
LOGDIR="${ROOT}/results/revision_logs"
mkdir -p "$LOGDIR"
NJOBS="${NJOBS:-12}"
export MLDEX_MATRIX_CACHE_MAX=1
# One task per dispatch. The default of 8 hands a worker eight scenarios at a
# time, and joblib pre-dispatches the whole remaining queue that way, so once the
# tail is reached the workers that finish get nothing more while a couple grind
# through batches containing a slow SVR run. Measured: 2 of 10 workers busy and
# 19% of the available core-hours used. The runner documents this knob for exactly
# this case -- run costs here span 0.2 s (YAP1 ridge) to 280 s (PHOT SVR).
export MLDEX_BATCH_SIZE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export THERMAL_LOG="${LOGDIR}/thermal.log"

echo "$$" > "${LOGDIR}/eps.pid"
ps -o pgid= -p $$ | tr -d ' ' > "${LOGDIR}/eps.pgid"
setsid bash "${ROOT}/src/mldex/hpc/thermal_guard.sh" $$ 88 82 &
GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT

cd "$ROOT"
echo "=== [rev_eps] start $(date -Is) ===" | tee -a "${LOGDIR}/rev_eps.log"
"$PY" -m mldex.hpc.campaign \
    --grid "${ROOT}/src/mldex/hpc/campaign_rev_eps.json" \
    --out "${ROOT}/results/mldex_rev_eps.csv" \
    --n-jobs "$NJOBS" --n-cycles 40 --chunk-size 32 \
    >> "${LOGDIR}/rev_eps.log" 2>&1
echo "=== [rev_eps] exit $? $(date -Is) ===" | tee -a "${LOGDIR}/rev_eps.log"
echo "EPS EXTENSION DONE $(date -Is)" | tee -a "${LOGDIR}/eps_done.txt"
