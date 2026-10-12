#!/bin/bash
# MLDEx - Resubmit the incomplete Leipzig shards from a plan file, splitting stragglers into
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

set -euo pipefail

ROOT=/work2/py61jagu-MLDEX
SCRIPT="$ROOT/src/mldex/hpc/run_leipzig_cpu.sbatch"
K=80
CHAIN_DEPTH=${MLDEX_CHAIN_DEPTH:-3}
# Shorter walltime backfills far sooner on t3000; the cooperative stop is 20 h, so a stage
# only needs to outlast the longest single run (~6 h) plus its startup.
WALLTIME=${MLDEX_JOB_TIME:-2-00:00:00}

: "${PLAN:?PLAN=<plan file> is required}"
: "${MLDEX_DONE:?MLDEX_DONE=<completed-run snapshot> is required}"
test "${CONFIRM:-}" = RUN || {
  echo "dry gate: set CONFIRM=RUN to submit the plan" >&2
  exit 4
}
cd "$ROOT"
test -s "$PLAN" || { echo "missing plan $PLAN" >&2; exit 3; }
test -s "$MLDEX_DONE" || { echo "missing done snapshot $MLDEX_DONE" >&2; exit 3; }
test -s config/leipzig_matrix_shards_80.json || { echo "missing shard manifest" >&2; exit 3; }
mkdir -p results/hpc_logs/leipzig results/leipzig

if squeue -h --me -o '%j' | grep -q '^mldex_prod_'; then
  echo "campaign jobs already queued or running; refusing to submit over them" >&2
  exit 5
fi

submit_stage() {
  local name=$1 shard=$2 sub=$3 partition=$4 cpus=$5 mem_gb=$6 dependency=$7 prequeued=$8
  local args=(--parsable --job-name="$name"
    --partition="$partition" --cpus-per-task="$cpus"
    --mem="${mem_gb}G" --time="$WALLTIME"
    --export="ALL,MLDEX_SHARD=$shard/$K,MLDEX_SUBSHARD=$sub,MLDEX_DONE=$MLDEX_DONE,MLDEX_CHUNK=${MLDEX_CHUNK:-16},MLDEX_TIME_BUDGET_S=${MLDEX_TIME_BUDGET_S:-72000},MLDEX_RUN_TIMEOUT_S=${MLDEX_RUN_TIMEOUT_S:-0},MLDEX_CKPT_DIR=${MLDEX_CKPT_DIR:-$ROOT/results/leipzig/ckpt},MLDEX_MEM_GB=$mem_gb,MLDEX_WALLTIME=$WALLTIME,MLDEX_SUCCESSOR_PREQUEUED=$prequeued")
  [ -n "$dependency" ] && args+=(--dependency="afterany:$dependency")
  sbatch "${args[@]}" "$SCRIPT"
}

# Breadth-first: every first stage enters the queue before any successor.
declare -a NAME SHARD SUB PART CPUS MEM LAST
n=0
while read -r shard M partition cpus mem_gb _; do
  [[ -z "${shard:-}" || "$shard" == \#* ]] && continue
  [[ "$shard" =~ ^[0-9]+$ ]] && ((shard < K)) || { echo "bad shard $shard" >&2; exit 3; }
  [[ "$M" =~ ^[1-9][0-9]*$ ]] || { echo "bad M for shard $shard" >&2; exit 3; }
  case "$partition" in t3000|paul) ;; *) echo "partition $partition not allowed" >&2; exit 3;; esac
  for ((j=0; j<M; j++)); do
    if ((M == 1)); then
      NAME[$n]="mldex_prod_${partition}_${shard}"; SUB[$n]=""
    else
      NAME[$n]="mldex_prod_${partition}_${shard}s${j}"; SUB[$n]="$j/$M"
    fi
    SHARD[$n]=$shard; PART[$n]=$partition; CPUS[$n]=$cpus; MEM[$n]=$mem_gb; LAST[$n]=""
    n=$((n + 1))
  done
done < "$PLAN"

for ((round=0; round<CHAIN_DEPTH; round++)); do
  if ((round + 1 < CHAIN_DEPTH)); then prequeued=1; else prequeued=0; fi
  for ((x=0; x<n; x++)); do
    LAST[$x]=$(submit_stage "${NAME[$x]}" "${SHARD[$x]}" "${SUB[$x]}" "${PART[$x]}" \
      "${CPUS[$x]}" "${MEM[$x]}" "${LAST[$x]}" "$prequeued")
    printf '%s shard=%s sub=%s stage=%d/%d job=%s\n' "${PART[$x]}" "${SHARD[$x]}" \
      "${SUB[$x]:-whole}" "$((round + 1))" "$CHAIN_DEPTH" "${LAST[$x]}"
  done
done
echo "submitted $((n * CHAIN_DEPTH)) jobs for $n (sub-)shards"
