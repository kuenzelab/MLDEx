#!/usr/bin/env bash
# MLDEx - CPU sweep on ONE Barnard allocation, per shard, fully hands-off
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

#SBATCH --job-name=mldex_sweep
#SBATCH --account=p_sdslnmrdata      # Switched BACK on 2026-08-20. p_proteome carried the campaign
                                     # to 56.6% and ~149k billing units; this account was left in
                                     # April because its fairshare had fallen to 0.015 and nothing
                                     # scheduled. It had recovered to 0.167 when last measured
                                     # (2026-08-17). VERIFY with `sshare -U` before submitting:
                                     # if it is still depleted, jobs will queue indefinitely
                                     # rather than fail, which looks identical to a stalled sweep.
#SBATCH --partition=barnard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24           # 24 per allocation: small requests backfill quickly and
                                     # start without queueing. Ask for MORE ALLOCATIONS, not
                                     # bigger ones -- see SHARDS in submit_campaign.sh.
#SBATCH --mem=120G                   # scaled from the 48-core/240G request that ran clean.
                                     # The OOM guard is the bounded matrix cache, not the mem
                                     # request: 27 of 40 shards were OOM-killed at n_jobs=104
                                     # with an unbounded per-worker cache.
#SBATCH --time=1-00:00:00            # 1-day legs are backfill-eligible, so they start sooner
                                     # than a 7-day leg would. The chain handles the rest.
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@600
#SBATCH --output=results/hpc_logs/%x_%j.out
#SBATCH --error=results/hpc_logs/%x_%j.err
# ============================================================================
set -uo pipefail    # NOT -e: non-zero codes drive the chain logic below

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p results/hpc_logs

export PYTHONNOUSERSITE=1
# Prefer an env living INSIDE the repo (envs/mldex) so the job needs no module load and no
# `conda activate`; fall back to MLDEX_CONDA_ENV, then to whatever python is on PATH.
: "${MLDEX_CONDA_ENV:=$SLURM_SUBMIT_DIR/envs/mldex}"
if [ -x "$MLDEX_CONDA_ENV/bin/python" ]; then
  export PATH="$MLDEX_CONDA_ENV/bin:$PATH"
else
  echo "[run] WARNING: no env at $MLDEX_CONDA_ENV -- using $(command -v python)" >&2
fi
export PYTHONPATH="${SLURM_SUBMIT_DIR:-$(pwd)}/src:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-$SLURM_SUBMIT_DIR/.hf_cache}"
export TORCH_HOME="${TORCH_HOME:-$SLURM_SUBMIT_DIR/.torch_cache}"
export HF_HUB_OFFLINE=1              # compute nodes have no outbound network
export TRANSFORMERS_OFFLINE=1
export MLDEX_DATA_DIR="${MLDEX_DATA_DIR:-$SLURM_SUBMIT_DIR/data/libraries}"
# --- external assets the four structure/MSA representations need ----------------------
# Not pip-installable, so they are located by path. preflight reports any that are missing.
# The MLDEX_* spellings are what the feature modules read; both are exported so either
# works and an operator following the old runbook is not silently ignored.
export MLDEX_PDB_DIR="${MLDEX_PDB_DIR:-$SLURM_SUBMIT_DIR/data/structures}"
export MLDEX_MSA_DIR="${MLDEX_MSA_DIR:-$SLURM_SUBMIT_DIR/data/msa}"
export MLDEX_PROSST_DIR="${MLDEX_PROSST_DIR:-$SLURM_SUBMIT_DIR/external/ProSST}"
export MLDEX_PROTEINMPNN_DIR="${MLDEX_PROTEINMPNN_DIR:-$SLURM_SUBMIT_DIR/external/ProteinMPNN}"
export MLDEX_FASPR="${MLDEX_FASPR:-$SLURM_SUBMIT_DIR/external/FASPR/FASPR}"
export MLDEX_PDB_DIR="$MLDEX_PDB_DIR"
export MLDEX_MSA_DIR="$MLDEX_MSA_DIR"
export MLDEX_PROSST_DIR="$MLDEX_PROSST_DIR"
export MLDEX_PROTEINMPNN_DIR="$MLDEX_PROTEINMPNN_DIR"
export MLDEX_FASPR="$MLDEX_FASPR"

# --- OOM guard: bound each worker's LRU matrix cache -------------------------
# Scenarios run grouped by matrix, so a small cache still hits ~100%. This, not the mem
# request, is what stopped the OOM kills.
export MLDEX_MATRIX_CACHE_MAX="${MLDEX_MATRIX_CACHE_MAX:-3}"
export MLDEX_CHUNK="${MLDEX_CHUNK:-64}"        # checkpoint cadence, not a barrier

# --- ONE TASK PER DISPATCH ---------------------------------------------------
# THE FIX THE PREVIOUS CAMPAIGN NEVER GOT. joblib's default batch of 8 pre-dispatches the
# remaining queue, so workers finishing early have nothing to take while a few grind through
# batches holding a slow run. Measured here at 2 of 10 workers busy, 19% of core-hours used.
# The old campaign set this nowhere and ran on the default throughout -- consistent with the
# straggler tail that was worked around by tripling cpus-per-task instead.
export MLDEX_BATCH_SIZE="${MLDEX_BATCH_SIZE:-1}"

# --- longest-processing-time-first ordering ----------------------------------
# Run costs span ~4,300x. Simulated at 512 cores: a 5,000-task slice runs at 83% utilisation
# in grid order and 99% longest-first; 20,000 tasks 95% -> 100%. Set MLDEX_ORDER=grid to
# restore the old order.
export MLDEX_ORDER="${MLDEX_ORDER:-lpt}"
# Shard on the matrix group so this allocation touches few of the 448 (library,
# representation) matrices; longest-first then reorders within them instead of thrashing.
export MLDEX_SHARD_BY="${MLDEX_SHARD_BY:-matrix}"

# --- workers == cores Slurm ACTUALLY gave us ---------------------------------
# PIKA flagged ~90% idle when n_jobs was set by hand: cpus-per-task is allocated as logical
# CPUs under hyperthreading, so a hand-picked worker count left half the cores idle. nproc
# reports what we really have.
_CORES="$(nproc 2>/dev/null || echo 24)"
export MLDEX_NJOBS="${MLDEX_NJOBS:-$(( _CORES > 2 ? _CORES - 2 : _CORES ))}"

# --- one BLAS thread per worker ----------------------------------------------
# Each worker fits a regressor whose BLAS/OpenMP would otherwise grab every core; N workers
# x N threads oversubscribes and thrashes, worst in the GP/XGBoost phase. Worth ~10% util.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

RUN_SCRIPT="${MLDEX_RUN_SCRIPT:-$SLURM_SUBMIT_DIR/src/mldex/hpc/run.sbatch}"
OUT="${MLDEX_OUT:-results/mldex_master.csv}"
GRACE_S="${MLDEX_GRACE_S:-1800}"

if [ -n "${MLDEX_SHARD:-}" ]; then
  SI="${MLDEX_SHARD%/*}"; SK="${MLDEX_SHARD#*/}"
  SHARD_CSV="${OUT%.csv}.shard${SI}of${SK}.csv"
  # keep the heartbeat/status pointed at the file this job actually writes
  if [ -n "${MLDEX_SUBSHARD:-}" ]; then
    SJ="${MLDEX_SUBSHARD%/*}"; SM="${MLDEX_SUBSHARD#*/}"
    SHARD_CSV="${SHARD_CSV%.csv}.sub${SJ}of${SM}.csv"
    SI="${SI}sub${SJ}"
  fi
else
  SI="-"; SK="-"; SHARD_CSV="$OUT"
fi
STATUS_FILE="results/hpc_logs/STATUS.shard${SI}.txt"

RESUBMITTED=0
resubmit_successor() {
  [ "$RESUBMITTED" = "1" ] && return 0
  RESUBMITTED=1
  local NEXT
  # Preserve the job NAME so successors of different sweeps stay distinguishable and
  # cancellable by name.
  # --account explicitly: a running job's account CANNOT be changed (scontrol refuses with
  # "Job is no longer pending execution"), so migration happens only when a leg chains. The
  # script directive already does this, but stating it on the command line makes it immune
  # to an inherited SBATCH_ACCOUNT in the submitting environment, which would silently pin
  # successors to the old, depleted account forever.
  NEXT=$(sbatch --parsable --job-name="${SLURM_JOB_NAME:-mldex_sweep}" \
      --account="${MLDEX_ACCOUNT:-p_sdslnmrdata}" \
      ${MLDEX_SHARD:+--export=ALL,MLDEX_SHARD="$MLDEX_SHARD"${MLDEX_SUBSHARD:+,MLDEX_SUBSHARD="$MLDEX_SUBSHARD"}} "$RUN_SCRIPT")
  echo "[run] >>> auto-continued: successor job $NEXT (shard ${SI}/${SK}) $(date)"
}
on_signal() {
  echo "[run] !!! USR1/TERM near walltime -> auto-continuing $(date)"
  [ -n "${PYPID:-}" ] && kill -TERM "$PYPID" 2>/dev/null
  resubmit_successor
  exit 0
}
trap on_signal USR1 TERM

WALL_S="$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null \
          | grep -oP 'TimeLimit=\K[0-9:-]+' \
          | awk -F'[-:]' '{n=NF;s=$n;if(n>=2)s+=60*$(n-1);if(n>=3)s+=3600*$(n-2);if(n>=4)s+=86400*$(n-3);print s}')"
WALL_S="${WALL_S:-86400}"
export MLDEX_TIME_BUDGET_S=$(( WALL_S - GRACE_S ))

# --- ENV GATE: fail in the first second, not after days of error rows -----------------
# A job that starts in an environment missing ankh or torch_scatter does not crash: it
# writes error rows for those representations and completes "successfully" with a tenth of
# the design missing. That is far worse than not starting. There WAS a weak envs/mldex on
# the workspace that this default would have picked.
python - <<'GATE' || { echo "[run] ABORTING: environment is not campaign-capable" >&2; exit 3; }
import importlib, sys
required = ["numpy", "pandas", "sklearn", "xgboost", "lightgbm", "joblib", "optuna", "yaml"]
representational = ["torch", "transformers", "esm", "ankh", "torch_scatter"]
missing = [m for m in required if not importlib.util.find_spec(m)]
if missing:
    print("[gate] FATAL, campaign cannot run:", ", ".join(missing)); sys.exit(1)
absent = [m for m in representational if not importlib.util.find_spec(m)]
if absent:
    print("[gate] FATAL, representations would silently become error rows:",
          ", ".join(absent)); sys.exit(1)
print("[gate] environment is campaign-capable")
GATE

echo "========================================================================"
echo "[run] START $(date) host=$(hostname) job=$SLURM_JOB_ID shard=${SI}/${SK}"
echo "[run] cpus=${SLURM_CPUS_PER_TASK:-?} nproc=${_CORES} workers=${MLDEX_NJOBS}"
echo "[run] batch=${MLDEX_BATCH_SIZE} order=${MLDEX_ORDER} shard_by=${MLDEX_SHARD_BY}"
echo "[run] grid=${MLDEX_GRID:-config/campaign_mldex16.json}"
echo "[run] wall=${WALL_S}s budget=${MLDEX_TIME_BUDGET_S}s csv=$SHARD_CSV"
echo "========================================================================"

HEARTBEAT_S="${MLDEX_HEARTBEAT_S:-600}"
heartbeat() {
  while :; do
    sleep "$HEARTBEAT_S"
    local now rows
    now=$(date '+%F %T'); rows=$([ -f "$SHARD_CSV" ] && wc -l < "$SHARD_CSV" || echo 0)
    echo "[health $now] shard ${SI}/${SK} ALIVE | csv_rows=$rows | append-only, resume-safe"
    printf 'shard=%s/%s\nstatus=RUNNING_HEALTHY\nupdated=%s\njob=%s\nhost=%s\ncsv_rows=%s\n' \
      "$SI" "$SK" "$now" "$SLURM_JOB_ID" "$(hostname)" "$rows" > "$STATUS_FILE"
  done
}
heartbeat & HB_PID=$!

# --shard MUST be forwarded. This script parsed MLDEX_SHARD for its own status file,
# CSV name, heartbeat and self-chaining, but never passed it to the campaign -- so every
# allocation ran the FULL 580,608-scenario grid instead of its 1/K slice, and all of them
# appended to the same results/mldex_master.csv. At SHARDS=80 that is 80x the compute,
# 80 writers racing on one file, and a heartbeat reporting csv_rows=0 forever because it
# watches a shard CSV nothing ever creates.
python -m mldex.hpc.campaign \
    --n-jobs "${MLDEX_NJOBS}" \
    --out "$OUT" \
    --chunk-size "${MLDEX_CHUNK}" \
    ${MLDEX_SHARD:+--shard "$MLDEX_SHARD"} \
    --grid "${MLDEX_GRID:-$SLURM_SUBMIT_DIR/config/campaign_mldex16.json}" &
PYPID=$!
wait "$PYPID"; CODE=$?
kill "$HB_PID" 2>/dev/null

if [ "$CODE" -eq 0 ]; then
    echo "[run] === COMPLETE for shard ${SI}/${SK} (no resubmit) $(date) ==="
    printf 'status=COMPLETE\nupdated=%s\n' "$(date '+%F %T')" > "$STATUS_FILE"; exit 0
elif [ "$CODE" -eq 75 ]; then
    echo "[run] budget hit, scenarios remain -> auto-continuing $(date)"
    resubmit_successor; exit 0
else
    echo "[run] exited $CODE — NOT auto-continuing (real error) $(date)" >&2
    printf 'status=ERROR code=%s\nupdated=%s\n' "$CODE" "$(date '+%F %T')" > "$STATUS_FILE"
    exit "$CODE"
fi
