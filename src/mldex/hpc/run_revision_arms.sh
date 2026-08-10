#!/usr/bin/env bash
# The three reviewer-requested arms, run back to back on the workstation under the
# thermal guard. Each is an INTERNAL contrast -- the comparison lives entirely inside
# its own CSV -- so the environment only has to be consistent within an arm, not
# identical to the HPC corpus. The interpreter is pinned explicitly because a previous
# run silently used a different conda base and lost 288 runs to a missing regressor.
#
#   D1  campaign_rev_acq.json    greedy | ei | eps_greedy       4 libraries
#   D2  campaign_rev_phot.json   delta_excl 0.5 | 999           PHOT, filtered vs not
#   C2  campaign_rev_yap1.json   start ddg | ddg_stable         YAP1 seed-pool sort
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY=/opt/anaconda3/bin/python3           # same interpreter the GB1 arm used
LOGDIR="${ROOT}/results/revision_logs"
mkdir -p "$LOGDIR"

# 10 of 24 threads on a 12-core 5900X. The worker count is the PRIMARY throttle -- it sets
# package power. The guard is the ceiling, not the regulator: at 14 workers the die sat
# above its threshold continuously and the campaign spent 83.5% of its wall-clock
# suspended. Raise this only together with a measurement of the steady-state temperature.
NJOBS="${NJOBS:-12}"
export FASTBENCH_MATRIX_CACHE_MAX=1
# One task per dispatch. The default of 8 hands a worker eight scenarios at a
# time, and joblib pre-dispatches the whole remaining queue that way, so once the
# tail is reached the workers that finish get nothing more while a couple grind
# through batches containing a slow SVR run. Measured: 2 of 10 workers busy and
# 19% of the available core-hours used. The runner documents this knob for exactly
# this case -- run costs here span 0.2 s (YAP1 ridge) to 280 s (PHOT SVR).
export FASTBENCH_BATCH_SIZE=1     # PHOT descriptor matrices are large; 1 is enough
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export THERMAL_LOG="${LOGDIR}/thermal.log"

echo "$$" > "${LOGDIR}/launcher.pid"
ps -o pgid= -p $$ | tr -d ' ' > "${LOGDIR}/launcher.pgid"   # kill by GROUP, never by name

# setsid, so the guard lands in its OWN process group. A plain `... &` child is in this
# script's group, which is the group the guard suspends -- it would stop itself along with
# the campaign and leave nothing running to resume either.
setsid bash "${ROOT}/src/mldex/hpc/thermal_guard.sh" $$ 88 82 &
GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT

run_arm () {
  local tag="$1" grid="$2"
  local out="${ROOT}/results/mldex_${tag}.csv"
  echo "=== [${tag}] start $(date -Is) ===" | tee -a "${LOGDIR}/${tag}.log"
  "$PY" -m mldex.hpc.campaign \
      --grid "${ROOT}/src/mldex/hpc/${grid}" \
      --out "$out" --n-jobs "$NJOBS" --n-cycles 40 --chunk-size 32 \
      >> "${LOGDIR}/${tag}.log" 2>&1
  echo "=== [${tag}] exit $? $(date -Is) ===" | tee -a "${LOGDIR}/${tag}.log"
}

cd "$ROOT"
run_arm rev_acq   campaign_rev_acq.json
run_arm rev_phot  campaign_rev_phot.json
run_arm rev_yap1  campaign_rev_yap1.json
echo "ALL REVISION ARMS DONE $(date -Is)" | tee -a "${LOGDIR}/done.txt"
