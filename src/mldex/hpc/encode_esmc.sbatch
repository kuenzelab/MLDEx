#!/usr/bin/env bash
# MLDEx - ESM-C 600M embedding cache, one library per array task, each at the hidden
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

#SBATCH --job-name=mldex_encode_esmc
#SBATCH --account=p_proteome
#SBATCH --partition=capella
#SBATCH --array=0-15                  # 16 libraries, one GPU each
#SBATCH --nodes=1                     # Capella cli_filter requires an explicit node count
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=180G
#SBATCH --time=12:00:00               # GB1pairs (537k) and HIS7 (496k) are the long poles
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
# mldex lives under src/, not the repo root. Without /src every task died with
# ModuleNotFoundError before touching a GPU.
export PYTHONPATH="$SLURM_SUBMIT_DIR/src:${PYTHONPATH:-}"

# Asset paths, matching encode.sbatch. data/ layouts are FLAT (data/structures/*.pdb,
# data/msa/*), not the nested pdb//msa/ subdirectories an earlier revision assumed.
export MLDEX_DATA_DIR="${MLDEX_DATA_DIR:-$SLURM_SUBMIT_DIR/data/libraries}"
export MLDEX_CACHE_DIR="${MLDEX_CACHE_DIR:-$SLURM_SUBMIT_DIR/cache}"
export MLDEX_PDB_DIR="${MLDEX_PDB_DIR:-$SLURM_SUBMIT_DIR/data/structures}"
export MLDEX_MSA_DIR="${MLDEX_MSA_DIR:-$SLURM_SUBMIT_DIR/data/msa}"
export MLDEX_PDB_DIR="$MLDEX_PDB_DIR"
export MLDEX_MSA_DIR="$MLDEX_MSA_DIR"

# weights were prefetched into the workspace HF cache; compute nodes are offline.
export HF_HOME="${HF_HOME:-$SLURM_SUBMIT_DIR/.hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

LIBS=(YAP1 RASK GFP PHOT GB1 GCN4 GRB2 PABP AAV2 BLAT PARD3 PARD3b STAB1 STAB2 HIS7 GB1pairs)
LIB="${LIBS[${SLURM_ARRAY_TASK_ID:-0}]}"

# --- gates: fail loudly here rather than silently encoding the wrong thing ---
if ! python -c "import mldex" 2>/dev/null; then
    echo "[encode_esmc] FATAL: cannot import mldex from $ESMC_ENV (PYTHONPATH=$PYTHONPATH)" >&2
    exit 3
fi
if [ ! -f config/esmc_layers.json ]; then
    echo "[encode_esmc] FATAL: config/esmc_layers.json missing." >&2
    echo "  Run esmc_layer_sweep.sbatch first. Without it the 12 libraries outside the" >&2
    echo "  published corpus encode at the FINAL layer while the other four use a tuned" >&2
    echo "  one -- a mixed read-out inside one factor level, and silent." >&2
    exit 3
fi
if ! python -c "
import json,sys
d=json.load(open('config/esmc_layers.json'))
sys.exit(0 if '$LIB' in d else 1)" 2>/dev/null; then
    echo "[encode_esmc] FATAL: no swept layer for $LIB in config/esmc_layers.json" >&2
    exit 3
fi

echo "[encode_esmc] START $(date) host=$(hostname) lib=$LIB gpu=${CUDA_VISIBLE_DEVICES:-none} env=$ESMC_ENV"
python -m mldex.hpc.encode_esmc "$LIB"
CODE=$?
echo "[encode_esmc] EXIT $CODE for $LIB $(date)"
exit "$CODE"
