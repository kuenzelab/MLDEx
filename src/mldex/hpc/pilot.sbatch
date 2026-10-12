#!/usr/bin/env bash
# MLDEx - Pilot timing on a Capella node (GPU for prost_t5 encode; CPU for the timed runs)
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

#SBATCH --job-name=mldex_pilot
#SBATCH --account=p_sdslnmrdata
##SBATCH --mail-user=rasi995g@mailbox.tu-dresden.de   # TODO: your address, then uncomment
##SBATCH --mail-type=END,FAIL
#SBATCH --partition=capella
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14           # Capella caps cores at 14 per requested GPU
#SBATCH --mem=180G
#SBATCH --time=08:00:00
#SBATCH --output=results/hpc_logs/%x_%j.out
#SBATCH --error=results/hpc_logs/%x_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p results/hpc_logs
export PYTHONNOUSERSITE=1
if [ -n "${MLDEX_CONDA_ENV:-}" ]; then
  export PATH="$MLDEX_CONDA_ENV/bin:$PATH"
fi
export HF_HOME="${HF_HOME:-$SLURM_SUBMIT_DIR/.hf_cache}"
export TORCH_HOME="${TORCH_HOME:-$SLURM_SUBMIT_DIR/.torch_cache}"
# no outbound network on compute nodes -> local cache only (see encode.sbatch)
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "[pilot] host=$(hostname) python=$(python -c 'import sys;print(sys.executable)') $(date)"
python -m mldex.hpc.pilot
echo "[pilot] done $(date)"
