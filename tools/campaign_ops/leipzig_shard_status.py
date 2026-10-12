# MLDEx - Per-shard completion of the Leipzig MLDEx resume
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Per-shard completion of the Leipzig MLDEx resume.

Counts, for every frozen matrix shard, the scenarios of the non-GP grid that are not yet in
the completed-run index or that shard's output CSV. Same membership and resume rules as
``run_campaign``, so the printed remainder is what the next job on that shard would run.

Usage (from the workspace root):
    PYTHONPATH=src envs/mldex/bin/python tools/leipzig_shard_status.py [--csv out.csv]

Author: Raj
License: MIT
"""
import argparse
import glob
import json
import os
from collections import Counter

import pandas as pd

from mldex.simulation.runner import build_grid

ROOT = os.environ.get("MLDEX_ROOT", "/work2/py61jagu-MLDEX")
GRID = f"{ROOT}/config/campaign_mldex16_nongp.json"
DONE = f"{ROOT}/results/completed_run_ids.csv"
MANIFEST = f"{ROOT}/config/leipzig_matrix_shards_80.json"
OUT_GLOB = f"{ROOT}/results/leipzig/mldex_remaining.shard*of80*.csv"  # includes .sub<j>of<M>.csv
TOTAL = 557_171


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="write the per-shard table here")
    args = ap.parse_args()

    with open(GRID) as fh:
        grid = json.load(fh)
    with open(MANIFEST) as fh:
        manifest = json.load(fh)
    k, assign = int(manifest["k"]), manifest["assignments"]

    done = set(pd.read_csv(DONE, usecols=["run_id"])["run_id"].dropna().astype(str))
    n_index = len(done)
    new = set()
    for path in sorted(glob.glob(OUT_GLOB)):
        new.update(pd.read_csv(path, usecols=["run_id"])["run_id"].dropna().astype(str))
    done |= new

    total, left = Counter(), Counter()
    for s in build_grid(grid):
        i = int(assign[f"{s['dataset']}|{s['embedding']}"])
        total[i] += 1
        if s["run_id"] not in done:
            left[i] += 1

    rows = [dict(shard=i, assigned=total[i], remaining=left[i]) for i in range(k)]
    df = pd.DataFrame(rows)
    if args.csv:
        df.to_csv(args.csv, index=False)
    for r in rows:
        if r["remaining"]:
            print(f"shard={r['shard']} remaining={r['remaining']}")
    overall = len(done)
    print(f"index={n_index} resumed_new={len(new)} overall={overall}/{TOTAL} "
          f"({100 * overall / TOTAL:.2f}%) remaining={sum(left.values())} "
          f"incomplete_shards={sum(1 for r in rows if r['remaining'])}")


if __name__ == "__main__":
    main()
