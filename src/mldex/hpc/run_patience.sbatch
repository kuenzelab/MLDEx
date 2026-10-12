#!/bin/bash
# MLDEx - Patience-free arm: every campaign runs to exactly 400 acquired assays with no plateau
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

#SBATCH --job-name=mldex_pat
#SBATCH --partition=t3000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --hint=nomultithread
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/work2/py61jagu-MLDEX/results/hpc_logs/leipzig/%x_%j.out
#SBATCH --error=/work2/py61jagu-MLDEX/results/hpc_logs/leipzig/%x_%j.err

set -uo pipefail
ROOT=/work2/py61jagu-MLDEX
PY="$ROOT/envs/mldex/bin/python"
: "${NGAIN:?NGAIN is required}"
: "${MLDEX_SHARD:?MLDEX_SHARD=i/K is required}"
CYCLES=$((400 / NGAIN))

cd "$ROOT"
mkdir -p results/hpc_logs/leipzig results/patience results/patience/ckpt
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$ROOT/src"
export MLDEX_DATA_DIR="$ROOT/data/libraries" MLDEX_CACHE_DIR="$ROOT/cache"
export MLDEX_MATRIX_CACHE_MAX=1 MLDEX_BATCH_SIZE=1 MLDEX_ORDER=lpt MLDEX_SHARD_BY=run
export MLDEX_CKPT_DIR="$ROOT/results/patience/ckpt"
export MLDEX_NJOBS="${MLDEX_NJOBS:-$((SLURM_CPUS_PER_TASK - 2))}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

echo "[pat] ngain=$NGAIN cycles=$CYCLES shard=$MLDEX_SHARD workers=$MLDEX_NJOBS host=$(hostname)"
"$PY" -m mldex.hpc.campaign \
  --n-jobs "$MLDEX_NJOBS" --chunk-size 1 --time-budget-s 144000 --no-precompute \
  --n-cycles "$CYCLES" \
  --out "$ROOT/results/patience/patience_g${NGAIN}.csv" \
  --grid "$ROOT/config/campaign_patience_g${NGAIN}.json" \
  --shard "$MLDEX_SHARD"
rc=$?
echo "[pat] rc=$rc"
[ "$rc" -eq 75 ] && exit 0 || exit "$rc"
