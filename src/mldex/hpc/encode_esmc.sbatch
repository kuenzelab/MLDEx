#!/usr/bin/env bash
# ============================================================================
# ESM-C 600M embedding cache, per library at its held-out-selected hidden layer
# (GFP 2 · PHOT 28 · RASK 0 · YAP1 7). Capella GPU, the SEPARATE esmc env.
#   sbatch src/mldex/hpc/encode_esmc.sbatch          # from a Capella login node
# 4-task array = one library per GPU. encode_cached skips a cache already on disk.
#SBATCH --job-name=mldex_encode_esmc
#SBATCH --account=p_proteome
#SBATCH --partition=capella
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=180G
#SBATCH --time=08:00:00              # PHOT (167k, 1-at-a-time) is the long pole
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=results/hpc_logs/%x_%A_%a.out
#SBATCH --error=results/hpc_logs/%x_%A_%a.err
# ============================================================================
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p results/hpc_logs cache

WS="${WS:-/data/horse/ws/rasi995g-ALEX_PROJECT}"
ESMC_ENV="${MLDEX_ESMC_ENV:-$WS/envs/esmc}"
export PATH="$ESMC_ENV/bin:$PATH"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$SLURM_SUBMIT_DIR:${PYTHONPATH:-}"
# weights were prefetched into the workspace HF cache; compute nodes are offline.
export HF_HOME="${HF_HOME:-$SLURM_SUBMIT_DIR/.hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

LIBS=(YAP1 RASK GFP PHOT)            # array 0..3; YAP1 first = fast canary
LIB="${LIBS[${SLURM_ARRAY_TASK_ID:-0}]}"

echo "[encode_esmc] START $(date) host=$(hostname) lib=$LIB gpu=${CUDA_VISIBLE_DEVICES:-none} env=$ESMC_ENV"
python -m mldex.hpc.encode_esmc "$LIB"
CODE=$?
echo "[encode_esmc] EXIT $CODE for $LIB $(date)"
exit "$CODE"
