#!/usr/bin/env bash
# MLDEx - Choose the ESM-C read-out layer for each library on held-out Spearman, BEFORE
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

#SBATCH --job-name=mldex_esmc_sweep
#SBATCH --account=p_proteome
#SBATCH --partition=capella
#SBATCH --array=0-15
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=180G
#SBATCH --time=06:00:00               # 36 layers x 2000 probe variants per library
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=results/hpc_logs/%x_%A_%a.out
#SBATCH --error=results/hpc_logs/%x_%A_%a.err
# ============================================================================
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p results/hpc_logs cache config/esmc_layers.d

WS="${WS:-/data/horse/ws/rasi995g-ALEX_PROJECT}"
ESMC_ENV="${MLDEX_ESMC_ENV:-$WS/envs/esmc}"
export PATH="$ESMC_ENV/bin:$PATH"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$SLURM_SUBMIT_DIR/src:${PYTHONPATH:-}"

export MLDEX_DATA_DIR="${MLDEX_DATA_DIR:-$SLURM_SUBMIT_DIR/data/libraries}"
export MLDEX_CACHE_DIR="${MLDEX_CACHE_DIR:-$SLURM_SUBMIT_DIR/cache}"
export MLDEX_PDB_DIR="${MLDEX_PDB_DIR:-$SLURM_SUBMIT_DIR/data/structures}"
export MLDEX_MSA_DIR="${MLDEX_MSA_DIR:-$SLURM_SUBMIT_DIR/data/msa}"
export MLDEX_PDB_DIR="$MLDEX_PDB_DIR"
export MLDEX_MSA_DIR="$MLDEX_MSA_DIR"

export HF_HOME="${HF_HOME:-$SLURM_SUBMIT_DIR/.hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# The sweep must NOT see a pinned layer: MLDEX_ESMC_LAYER is what it sets per
# iteration, and an inherited value would silence the whole search.
unset MLDEX_ESMC_LAYER MLDEX_ESMC_LAYER

LIBS=(YAP1 RASK GFP PHOT GB1 GCN4 GRB2 PABP AAV2 BLAT PARD3 PARD3b STAB1 STAB2 HIS7 GB1pairs)
LIB="${LIBS[${SLURM_ARRAY_TASK_ID:-0}]}"
OUT="config/esmc_layers.d/${LIB}.json"

if ! python -c "import mldex" 2>/dev/null; then
    echo "[esmc_sweep] FATAL: cannot import mldex from $ESMC_ENV (PYTHONPATH=$PYTHONPATH)" >&2
    exit 3
fi

echo "[esmc_sweep] START $(date) host=$(hostname) lib=$LIB gpu=${CUDA_VISIBLE_DEVICES:-none}"
python -m mldex.hpc.esmc_layer_sweep \
    --libraries "$LIB" \
    --n-probe "${MLDEX_ESMC_NPROBE:-2000}" \
    --out "$OUT"
CODE=$?
echo "[esmc_sweep] EXIT $CODE for $LIB $(date)"
exit "$CODE"
