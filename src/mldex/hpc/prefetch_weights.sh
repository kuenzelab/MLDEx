#!/usr/bin/env bash
# MLDEx - Pre-download all PLM weights the campaign needs, on a node WITH internet
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

export PYTHONNOUSERSITE=1
if [ -n "${MLDEX_CONDA_ENV:-}" ]; then
  export PATH="$MLDEX_CONDA_ENV/bin:$PATH"
fi
# Must match encode.sbatch's defaults so the compute node finds the weights.
export HF_HOME="${HF_HOME:-$(pwd)/.hf_cache}"
export TORCH_HOME="${TORCH_HOME:-$(pwd)/.torch_cache}"
mkdir -p "$HF_HOME" "$TORCH_HOME"

echo "[prefetch] python=$(python -c 'import sys;print(sys.executable)' 2>/dev/null)"
echo "[prefetch] HF_HOME=$HF_HOME"
echo "[prefetch] TORCH_HOME=$TORCH_HOME"
python -m mldex.hpc.prefetch_weights ${MLDEX_GRID:+}   # grid read from $MLDEX_GRID
rc=$?
echo "[prefetch] exit $rc  (0 = all weights local; 1 = some failed, see above)"
exit $rc
