#!/bin/bash
# MLDEx - Repair only MLDEx chain stages whose predecessor ended unsuccessfully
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
FIRST_JOB_ID=${MLDEX_FIRST_JOB_ID:-27345432}
K=80
CHAIN_DEPTH=${MLDEX_CHAIN_DEPTH:-10}
CAMPAIGN_START=${MLDEX_CAMPAIGN_START:-2026-08-25}

test "${CONFIRM:-}" = RUN || {
  echo "dry gate: set CONFIRM=RUN to cancel poisoned descendants and submit retries" >&2
  exit 4
}
cd "$ROOT"

declare -A restart_stage
while IFS='|' read -r job_id job_name state; do
  [[ "$job_id" =~ ^[0-9]+$ ]] || continue
  (( job_id >= FIRST_JOB_ID && job_id < FIRST_JOB_ID + K * CHAIN_DEPTH )) || continue
  [[ "$job_name" =~ ^mldex_prod_ ]] || continue
  [[ "$state" =~ ^(TIMEOUT|FAILED) ]] || continue
  ordinal=$((job_id - FIRST_JOB_ID))
  shard=$((ordinal % K))
  stage=$((ordinal / K))
  if [[ ! -v "restart_stage[$shard]" ]] || ((stage < restart_stage[$shard])); then
    restart_stage[$shard]=$stage
  fi
done < <(sacct -X -n -P -S "$CAMPAIGN_START" \
  -u "$USER" --format=JobIDRaw,JobName%40,State)

((${#restart_stage[@]})) || {
  echo "no failed campaign stages found"
  exit 0
}

placement() {
  local shard=$1
  if ((shard < 4)); then echo "t3000 16 48"
  elif ((shard < 48)); then echo "t3000 20 48"
  elif ((shard < 68)); then echo "paul 24 72"
  elif ((shard < 76)); then echo "polaris 30 96"
  else echo "sirius 24 72"
  fi
}

submit_stage() {
  local shard=$1 partition=$2 cpus=$3 mem_gb=$4 dependency=$5 prequeued=$6
  local args=(--parsable --job-name="mldex_prod_${partition}_${shard}"
    --partition="$partition" --cpus-per-task="$cpus"
    --mem="${mem_gb}G" --time=2-00:00:00
    --export="ALL,MLDEX_SHARD=$shard/$K,MLDEX_MEM_GB=$mem_gb,MLDEX_WALLTIME=2-00:00:00,MLDEX_SUCCESSOR_PREQUEUED=$prequeued")
  [ -n "$dependency" ] && args+=(--dependency="afterok:$dependency")
  [ "$partition" = polaris ] && args+=(--exclude=polaris08,polaris09,polaris10)
  sbatch "${args[@]}" "$SCRIPT"
}

for shard in $(printf '%s\n' "${!restart_stage[@]}" | sort -n); do
  stage=${restart_stage[$shard]}
  read -r partition cpus mem_gb <<< "$(placement "$shard")"
  name="mldex_prod_${partition}_${shard}"
  pending=$(squeue -h -u "$USER" -n "$name" -t PENDING -o '%A')
  if [ -n "$pending" ]; then
    echo "cancel shard=$shard poisoned_pending=$(tr '\n' ',' <<< "$pending")"
    scancel $pending
  fi

  previous=""
  for ((round=stage; round<CHAIN_DEPTH; round++)); do
    if ((round + 1 < CHAIN_DEPTH)); then prequeued=1; else prequeued=0; fi
    previous=$(submit_stage "$shard" "$partition" "$cpus" "$mem_gb" "$previous" "$prequeued")
    printf 'retry shard=%d stage=%d/%d job=%s\n' \
      "$shard" "$((round + 1))" "$CHAIN_DEPTH" "$previous"
  done
done
