#!/usr/bin/env python
# MLDEx - Encode one library with esmc_600m at its held-out-selected hidden layer and
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Encode one library with esmc_600m at its held-out-selected hidden layer and
write the mldex cache + a layer sidecar. Runs in the esmc env on a GPU node.

    python -m mldex.hpc.encode_esmc <LIBRARY>
"""
import json
import os
import sys

LIB = sys.argv[1]
os.environ["MLDEX_DATASET"] = LIB

import mldex.simulation.extras  # noqa: F401  (registers esmc_600m + ESMC_LAYERS)
from mldex.simulation.data import encode_cached, CACHE_DIR
from mldex.simulation.extras import _esmc_layer

# Resolve the layer the SAME WAY the encoder does. Reading the published-corpus
# ESMC_LAYERS dict directly -- as this did -- reported a layer the encode did not use:
# the four published libraries were logged at their old layer instead of the swept one,
# and the twelve others were logged as null. The encode was right; the provenance
# sidecar that records it was wrong, which is the worse of the two to get wrong.
layer = _esmc_layer()
if layer is None:
    raise SystemExit(f"[encode_esmc] no layer resolved for {LIB}; "
                     f"run esmc_layer_sweep.sbatch + esmc_layer_merge first")
print(f"[encode_esmc] {LIB}: esmc_600m @ hidden layer {layer}", flush=True)

ids, X, y, ddg = encode_cached(LIB, "esmc_600m")

meta = {"library": LIB, "model": "esmc_600m", "layer": layer,
        "n": int(len(ids)), "d": int(X.shape[1])}
with open(os.path.join(CACHE_DIR, f"{LIB}__esmc_600m.layer.json"), "w") as f:
    json.dump(meta, f, indent=2)

print(f"[encode_esmc] DONE {LIB} shape={tuple(X.shape)} layer={layer}", flush=True)
