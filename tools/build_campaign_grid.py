# MLDEx - Generate the launch grid from the configuration files
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Generate the launch grid from the configuration files.

The runner accepts a grid JSON and `mldex.hpc.campaign` carries a hard-coded default that is
still the old four-library block. Launching against that default would silently run the wrong
study, and nothing downstream would say so -- the CSV would simply contain four libraries.
So the grid is generated here from the same YAML the pre-registration refers to, and the
generated file records which config it came from.

The seeding and filter values are not free parameters: pre-registration 3.2 fixes uniform
seeding with no stability prefilter on every library, so `start` is uniform and `delta_excl`
is 999 (filter off). They are written from that rule rather than copied from an old campaign.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "config"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(CFG / "campaign_mldex16.json"))
    args = ap.parse_args()

    libs = yaml.safe_load((CFG / "libraries.yaml").read_text())
    reps = yaml.safe_load((CFG / "representations.yaml").read_text())
    regs = yaml.safe_load((CFG / "regressors.yaml").read_text())
    fac = yaml.safe_load((CFG / "factors.yaml").read_text())

    datasets = [e["name"] for e in libs["libraries"]]
    embeddings = [m for f in reps["families"].values() for m in f["members"]]
    models = [r["name"] for r in regs["regressors"]]
    d, sim = fac["design"], fac["simulation"]

    grid = {
        "_generated_from": "config/{libraries,representations,regressors,factors}.yaml",
        "_corpus": libs["corpus_name"],
        "datasets": datasets,
        "embeddings": embeddings,
        "models": models,
        "n_start": d["n_start"],
        "n_gain": d["n_gain"],
        "acquisitions": d["acquisitions"],
        "seeds": d["seeds"],
        # pre-registration 3.2: no stability prefilter on any library, uniform seeding.
        "delta_excl": [999.0],
        "start": ["uniform"],
        "hpo_every": [fac["hpo"]["every_n_cycles"]],
    }
    n = 1
    for k in ("datasets", "embeddings", "models", "n_start", "n_gain",
              "acquisitions", "seeds", "delta_excl", "start", "hpo_every"):
        n *= len(grid[k])
    grid["_n_scenarios"] = n

    Path(args.out).write_text(json.dumps(grid, indent=2) + "\n")
    print(f"{len(datasets)} libraries x {len(embeddings)} representations x "
          f"{len(models)} regressors")
    print(f"  x {len(d['n_start'])} n_start x {len(d['n_gain'])} n_gain "
          f"x {len(d['acquisitions'])} acquisitions x {len(d['seeds'])} seeds")
    print(f"= {n:,} scenarios")
    print(f"  delta_excl={grid['delta_excl']} (no prefilter), start={grid['start']}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
