#!/bin/bash
# MLDEx - Resume one non-GP MLDEx matrix shard on any Leipzig CPU-only partition
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

#SBATCH --job-name=mldex_prod
#SBATCH --partition=t3000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH --hint=nomultithread
#SBATCH --distribution=block:block
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/work2/py61jagu-MLDEX/results/hpc_logs/leipzig/%x_%j.out
#SBATCH --error=/work2/py61jagu-MLDEX/results/hpc_logs/leipzig/%x_%j.err

set -uo pipefail

ROOT=/work2/py61jagu-MLDEX
SCRIPT="$ROOT/src/mldex/hpc/run_leipzig_cpu.sbatch"
PY="$ROOT/envs/mldex/bin/python"
GRID="$ROOT/config/campaign_mldex16_nongp.json"
# MLDEX_DONE overrides the frozen index, e.g. the 2026-09-25 snapshot that sub-shards need.
DONE="${MLDEX_DONE:-$ROOT/results/completed_run_ids.csv}"
MANIFEST="$ROOT/config/leipzig_matrix_shards_80.json"
OUT="$ROOT/results/leipzig/mldex_remaining.csv"

: "${MLDEX_SHARD:?MLDEX_SHARD=i/80 is required}"
: "${MLDEX_MEM_GB:=48}"
: "${MLDEX_WALLTIME:=2-00:00:00}"
# Leave 28 hours for in-flight long scenarios after the 20-hour cooperative stop.
: "${MLDEX_TIME_BUDGET_S:=72000}"
# Rows are appended every MLDEX_CHUNK completed runs. The default 16 is right for a full
# shard; a small sub-shard holding fewer runs than that would keep every result in memory
# until the job ended, so a node failure at the tail would discard hours of work.
: "${MLDEX_CHUNK:=16}"
# Per-run cap, enforced by the MLDE loop between cycles (mlde.py). 0 = uncapped. A handful of
# GB1pairs x cheap-encoding x SVR runs need 50-70 h because each cycle costs 1-3 h on a
# 536,962-variant candidate pool, and no Leipzig partition allows more than 48 h, so without a
# cap those runs can only ever be killed by Slurm and lose everything. With it they terminate
# as final_status=timeout and keep their trajectory, which is the pre-registered censoring
# convention. Cycles are long, so the effective stop overshoots the cap by up to one cycle.
: "${MLDEX_RUN_TIMEOUT_S:=0}"
export MLDEX_RUN_TIMEOUT_S
# Mid-run checkpointing (mlde.py): the loop state is saved after every cycle, so a run that
# outlives its allocation resumes in the next stage instead of restarting. Without it a run
# longer than the 48 h partition limit can never complete. Verified to reproduce an
# uninterrupted run exactly, RNG stream included.
: "${MLDEX_CKPT_DIR:=$ROOT/results/leipzig/ckpt}"
export MLDEX_CKPT_DIR
mkdir -p "$MLDEX_CKPT_DIR"

cd "$ROOT"
mkdir -p results/hpc_logs/leipzig results/leipzig

if [ ! -s "$DONE" ]; then
  echo "[run] missing completed-run index: $DONE" >&2
  exit 3
fi
if [ ! -s "$MANIFEST" ]; then
  echo "[run] missing frozen shard manifest: $MANIFEST" >&2
  exit 3
fi

export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/src"
export MLDEX_DATA_DIR="$ROOT/data/libraries"
export MLDEX_CACHE_DIR="$ROOT/cache"
export MLDEX_DONE_FILE="$DONE"
export MLDEX_SHARD_MANIFEST="$MANIFEST"
export MLDEX_MATRIX_CACHE_MAX=1
export MLDEX_BATCH_SIZE=1
export MLDEX_ORDER=lpt
export MLDEX_SHARD_BY=matrix
export MLDEX_NJOBS="${MLDEX_NJOBS:-$((SLURM_CPUS_PER_TASK > 2 ? SLURM_CPUS_PER_TASK - 2 : 1))}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo "[run] start=$(date --iso-8601=seconds) job=$SLURM_JOB_ID host=$(hostname)"
echo "[run] account=$SLURM_JOB_ACCOUNT partition=$SLURM_JOB_PARTITION shard=$MLDEX_SHARD subshard=${MLDEX_SUBSHARD:-none}"
echo "[run] done_index=$DONE"
echo "[run] cpus=$SLURM_CPUS_PER_TASK workers=$MLDEX_NJOBS mem=${MLDEX_MEM_GB}G"
echo "[run] chunk=$MLDEX_CHUNK time_budget_s=$MLDEX_TIME_BUDGET_S walltime=$MLDEX_WALLTIME run_timeout_s=$MLDEX_RUN_TIMEOUT_S ckpt=$MLDEX_CKPT_DIR"

"$PY" -m mldex.hpc.campaign \
  --n-jobs "$MLDEX_NJOBS" \
  --chunk-size "$MLDEX_CHUNK" \
  --time-budget-s "$MLDEX_TIME_BUDGET_S" \
  --no-precompute \
  --out "$OUT" \
  --grid "$GRID" \
  --shard "$MLDEX_SHARD"
rc=$?

if [ "$rc" -eq 0 ]; then
  echo "[run] shard $MLDEX_SHARD complete at $(date --iso-8601=seconds)"
  exit 0
fi

if [ "$rc" -ne 75 ]; then
  echo "[run] shard $MLDEX_SHARD failed rc=$rc; refusing to chain" >&2
  exit "$rc"
fi

if [ "${MLDEX_SUCCESSOR_PREQUEUED:-0}" = 1 ]; then
  echo "[run] shard $MLDEX_SHARD incomplete; successor is already queued"
  exit 0
fi

next=$(sbatch --parsable \
  --job-name="$SLURM_JOB_NAME" \
  --account="$SLURM_JOB_ACCOUNT" \
  --partition="$SLURM_JOB_PARTITION" \
  --cpus-per-task="$SLURM_CPUS_PER_TASK" \
  --mem="${MLDEX_MEM_GB}G" \
  --time="$MLDEX_WALLTIME" \
  --export="ALL,MLDEX_SHARD=$MLDEX_SHARD,MLDEX_SUBSHARD=${MLDEX_SUBSHARD:-},MLDEX_DONE=$DONE,MLDEX_CHUNK=$MLDEX_CHUNK,MLDEX_TIME_BUDGET_S=$MLDEX_TIME_BUDGET_S,MLDEX_RUN_TIMEOUT_S=$MLDEX_RUN_TIMEOUT_S,MLDEX_CKPT_DIR=$MLDEX_CKPT_DIR,MLDEX_MEM_GB=$MLDEX_MEM_GB,MLDEX_WALLTIME=$MLDEX_WALLTIME,MLDEX_SUCCESSOR_PREQUEUED=0" \
  "$SCRIPT")
echo "[run] shard $MLDEX_SHARD incomplete; successor=$next"
exit 0
