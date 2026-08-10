#!/usr/bin/env python
# Encode one library with esmc_600m at its held-out-selected hidden layer and
# campaign grid -> scheduled runs on the cluster
#
# Author: Raj
# License: MIT
"""Encode one library with esmc_600m at its held-out-selected hidden layer and
write the mldex cache + a layer sidecar. Runs in the esmc env on a GPU node.

    python -m mldex.hpc.encode_esmc <LIBRARY>
"""
import json
import os
import sys

LIB = sys.argv[1]
os.environ["FASTBENCH_DATASET"] = LIB

import mldex.simulation.extras  # noqa: F401  (registers esmc_600m + ESMC_LAYERS)
from mldex.simulation.data import encode_cached, CACHE_DIR
from mldex.simulation.extras import ESMC_LAYERS

layer = ESMC_LAYERS.get(LIB)
print(f"[encode_esmc] {LIB}: esmc_600m @ hidden layer {layer}", flush=True)

ids, X, y, ddg = encode_cached(LIB, "esmc_600m")

meta = {"library": LIB, "model": "esmc_600m", "layer": layer,
        "n": int(len(ids)), "d": int(X.shape[1])}
with open(os.path.join(CACHE_DIR, f"{LIB}__esmc_600m.layer.json"), "w") as f:
    json.dump(meta, f, indent=2)

print(f"[encode_esmc] DONE {LIB} shape={tuple(X.shape)} layer={layer}", flush=True)
