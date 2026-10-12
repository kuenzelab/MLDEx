#!/usr/bin/env python3
# MLDEx - Build an atomic campaign-wide completed-run index from historical result shards
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Build an atomic campaign-wide completed-run index from historical result shards."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--pattern", default="mldex_master*.csv")
    ap.add_argument("--out", type=Path, default=Path("results/completed_run_ids.csv"))
    ap.add_argument("--expect", type=int, default=373_277)
    args = ap.parse_args()

    files = sorted(args.results.glob(args.pattern))
    if not files:
        raise SystemExit(f"no inputs matched {args.results / args.pattern}")

    done: set[str] = set()
    for i, path in enumerate(files, 1):
        for chunk in pd.read_csv(path, usecols=["run_id"], dtype={"run_id": "string"},
                                 chunksize=250_000):
            done.update(chunk["run_id"].dropna().astype(str))
        if i % 25 == 0 or i == len(files):
            print(f"[done-index] {i}/{len(files)} files; {len(done):,} unique runs",
                  flush=True)

    if args.expect and len(done) != args.expect:
        raise SystemExit(f"expected {args.expect:,} run IDs, found {len(done):,}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + f".tmp.{os.getpid()}")
    pd.DataFrame({"run_id": sorted(done)}).to_csv(tmp, index=False)
    os.replace(tmp, args.out)
    print(f"[done-index] wrote {len(done):,} IDs -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
