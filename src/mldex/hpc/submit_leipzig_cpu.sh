#!/bin/bash
# MLDEx - Submit 80 disjoint matrix shards and pre-queue a sequential chain for each shard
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
DONE="$ROOT/results/completed_run_ids.csv"
MANIFEST="$ROOT/config/leipzig_matrix_shards_80.json"
K=80
CHAIN_DEPTH=${MLDEX_CHAIN_DEPTH:-10}
RECOVERY_ALL_T3000=${MLDEX_RECOVERY_ALL_T3000:-0}

cd "$ROOT"
mkdir -p results/hpc_logs/leipzig results/leipzig

test -s "$DONE" || { echo "missing $DONE" >&2; exit 3; }
test -s "$MANIFEST" || { echo "missing $MANIFEST" >&2; exit 3; }
[[ "$CHAIN_DEPTH" =~ ^[1-9][0-9]*$ ]] || {
  echo "MLDEX_CHAIN_DEPTH must be a positive integer" >&2
  exit 3
}
test "${CONFIRM:-}" = RUN || {
  echo "dry gate: set CONFIRM=RUN after the CPU-partition pilots pass" >&2
  exit 4
}

if squeue -h --me -o '%j' | grep -q '^mldex_prod_'; then
  echo "production jobs already exist; refusing a duplicate submission" >&2
  exit 5
fi

submit_one() {
  local i=$1 partition=$2 cpus=$3 mem_gb=$4 dependency=$5 prequeued=$6
  local args=(--parsable
    --job-name="mldex_prod_${partition}_${i}" \
    --partition="$partition" \
    --cpus-per-task="$cpus" \
    --mem="${mem_gb}G" \
    --time=2-00:00:00 \
    --export="ALL,MLDEX_SHARD=$i/$K,MLDEX_MEM_GB=$mem_gb,MLDEX_WALLTIME=2-00:00:00,MLDEX_SUCCESSOR_PREQUEUED=$prequeued")
  if [ -n "$dependency" ]; then
    args+=(--dependency="afterok:$dependency")
  fi
  if [ "$partition" = polaris ]; then
    args+=(--exclude=polaris08,polaris09,polaris10)
  fi
  sbatch "${args[@]}" "$SCRIPT"
}

# Queue-latency-aware split. Idle t3000 receives most shards; the other partitions keep
# work queued so any newly available CPU node can contribute. Every shard remains bound to
# its original partition throughout its successor chain. Submit breadth-first so all first
# jobs enter the queue before any dependent successors.
declare -a PARTITIONS CPUS MEM_GB LAST_JOB
for ((i=0; i<K; i++)); do
  if [ "$RECOVERY_ALL_T3000" = 1 ] && ((i < 4)); then
    PARTITIONS[$i]=t3000; CPUS[$i]=16; MEM_GB[$i]=48
  elif [ "$RECOVERY_ALL_T3000" = 1 ] && ((i < 48)); then
    PARTITIONS[$i]=t3000; CPUS[$i]=20; MEM_GB[$i]=48
  elif [ "$RECOVERY_ALL_T3000" = 1 ] && ((i < 68)); then
    PARTITIONS[$i]=t3000; CPUS[$i]=20; MEM_GB[$i]=72
  elif [ "$RECOVERY_ALL_T3000" = 1 ] && ((i < 76)); then
    PARTITIONS[$i]=t3000; CPUS[$i]=20; MEM_GB[$i]=96
  elif [ "$RECOVERY_ALL_T3000" = 1 ]; then
    PARTITIONS[$i]=t3000; CPUS[$i]=20; MEM_GB[$i]=72
  elif ((i < 4)); then
    PARTITIONS[$i]=t3000; CPUS[$i]=16; MEM_GB[$i]=48
  elif ((i < 48)); then
    PARTITIONS[$i]=t3000; CPUS[$i]=20; MEM_GB[$i]=48
  elif ((i < 68)); then
    PARTITIONS[$i]=paul; CPUS[$i]=24; MEM_GB[$i]=72
  elif ((i < 76)); then
    PARTITIONS[$i]=polaris; CPUS[$i]=30; MEM_GB[$i]=96
  else
    PARTITIONS[$i]=sirius; CPUS[$i]=24; MEM_GB[$i]=72
  fi
done

for ((round=0; round<CHAIN_DEPTH; round++)); do
  if ((round + 1 < CHAIN_DEPTH)); then prequeued=1; else prequeued=0; fi
  for ((i=0; i<K; i++)); do
    LAST_JOB[$i]=$(submit_one "$i" "${PARTITIONS[$i]}" "${CPUS[$i]}" \
      "${MEM_GB[$i]}" "${LAST_JOB[$i]:-}" "$prequeued")
    printf '%s shard=%d/%d chain=%d/%d job=%s\n' \
      "${PARTITIONS[$i]}" "$i" "$K" "$((round + 1))" "$CHAIN_DEPTH" "${LAST_JOB[$i]}"
  done
done
