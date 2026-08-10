#!/usr/bin/env bash
# ============================================================================
# Pre-download all PLM weights the campaign needs, on a node WITH internet
# (a login node, or an interactive node), into the SAME caches the offline
# encode job reads. Run this ONCE before `sbatch encode.sbatch`.
#
#   export FASTBENCH_CONDA_ENV=/data/horse/ws/rasi995g-ALEX_PROJECT/envs/mldex
#   export FASTBENCH_GRID=src/mldex/hpc/campaign_1month.json      # optional
#   bash src/mldex/hpc/prefetch_weights.sh                        # run from the repo root
#
# IMPORTANT: run from the SAME directory you sbatch encode.sbatch from, so
# $HF_HOME / $TORCH_HOME resolve to the same .hf_cache / .torch_cache the job uses.
# If your login node needs a proxy for outbound HTTPS, export http_proxy/https_proxy
# first (see the ZIH compendium).
# ============================================================================
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

export PYTHONNOUSERSITE=1
if [ -n "${FASTBENCH_CONDA_ENV:-}" ]; then
  export PATH="$FASTBENCH_CONDA_ENV/bin:$PATH"
fi
# Must match encode.sbatch's defaults so the compute node finds the weights.
export HF_HOME="${HF_HOME:-$(pwd)/.hf_cache}"
export TORCH_HOME="${TORCH_HOME:-$(pwd)/.torch_cache}"
mkdir -p "$HF_HOME" "$TORCH_HOME"

echo "[prefetch] python=$(python -c 'import sys;print(sys.executable)' 2>/dev/null)"
echo "[prefetch] HF_HOME=$HF_HOME"
echo "[prefetch] TORCH_HOME=$TORCH_HOME"
python -m mldex.hpc.prefetch_weights ${FASTBENCH_GRID:+}   # grid read from $FASTBENCH_GRID
rc=$?
echo "[prefetch] exit $rc  (0 = all weights local; 1 = some failed, see above)"
exit $rc
