#!/usr/bin/env bash
# MLDEx - Create the MLDEx conda environment, install the package, and prove it works
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="${MLDEX_ENV:-mldex}"

cd "$ROOT"

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "[install] conda environment '$ENV_NAME' already exists; leaving it alone"
else
    echo "[install] creating conda environment '$ENV_NAME' from environment.yml"
    conda env create -n "$ENV_NAME" -f environment.yml
fi

# `conda run` rather than `conda activate`, which needs an interactive shell hook.
echo "[install] installing mldex in editable mode"
conda run -n "$ENV_NAME" --no-capture-output pip install -e .

echo "[install] smoke tests"
conda run -n "$ENV_NAME" --no-capture-output pytest -q

cat <<MSG

[install] done. Activate the environment before anything else:

    conda activate $ENV_NAME

The ESM-C representation needs a second environment, because its dependencies are
ABI-incompatible with the sweep environment:

    conda env create -n mldex-esmc -f environment-esmc.yml

MSG
