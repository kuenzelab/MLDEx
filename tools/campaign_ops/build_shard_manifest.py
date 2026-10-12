#!/usr/bin/env python3
# MLDEx - Freeze a load-balanced matrix-to-shard mapping for a resumed campaign
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Freeze a load-balanced matrix-to-shard mapping for a resumed campaign."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from mldex.simulation.cost_model import _library_sizes, predicted_seconds
from mldex.simulation.runner import build_grid


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_worker_groups(spec: str, shards: int) -> list[int]:
    workers: list[int] = []
    for group in spec.split(","):
        count, value = (int(x) for x in group.lower().split("x", 1))
        if count < 1 or value < 1:
            raise ValueError("worker group counts and values must be positive")
        workers.extend([value] * count)
    if len(workers) != shards:
        raise ValueError(
            f"--worker-groups expands to {len(workers)} shards, expected {shards}"
        )
    return workers


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=Path, required=True)
    ap.add_argument("--done", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shards", type=int, default=80)
    ap.add_argument("--worker-groups", default=None,
                    help="capacity groups as COUNTxWORKERS,...; defaults to equal capacity")
    ap.add_argument("--expect-remaining", type=int)
    args = ap.parse_args()

    if args.shards < 1:
        raise SystemExit("--shards must be positive")
    try:
        workers = (parse_worker_groups(args.worker_groups, args.shards)
                   if args.worker_groups else [1] * args.shards)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    grid = json.loads(args.grid.read_text())
    scenarios = build_grid(grid)
    done = set(pd.read_csv(args.done, usecols=["run_id"])["run_id"].dropna().astype(str))
    sizes = _library_sizes()

    group_counts: dict[str, int] = defaultdict(int)
    group_weights: dict[str, float] = defaultdict(float)
    for scenario in scenarios:
        key = f"{scenario['dataset']}|{scenario['embedding']}"
        group_counts.setdefault(key, 0)
        group_weights.setdefault(key, 0.0)
        if scenario["run_id"] in done:
            continue
        group_counts[key] += 1
        group_weights[key] += predicted_seconds(
            scenario["model"], sizes.get(scenario["dataset"], 50_000)
        )

    remaining = sum(group_counts.values())
    if args.expect_remaining is not None and remaining != args.expect_remaining:
        raise SystemExit(
            f"remaining-run mismatch: expected {args.expect_remaining}, found {remaining}"
        )

    # LPT bin packing assigns the heaviest remaining matrix to the lightest shard. Matrix
    # groups with no remaining work are included too, keeping the manifest exhaustive.
    heap = [(0.0, 0.0, 0, i) for i in range(args.shards)]
    heapq.heapify(heap)
    assignments: dict[str, int] = {}
    for key in sorted(group_weights, key=lambda x: (-group_weights[x], x)):
        _, load, count, shard = heapq.heappop(heap)
        assignments[key] = shard
        load += group_weights[key]
        count += group_counts[key]
        heapq.heappush(
            heap,
            (load / workers[shard], load, count, shard),
        )

    shard_weights = [0.0] * args.shards
    shard_counts = [0] * args.shards
    for key, shard in assignments.items():
        shard_weights[shard] += group_weights[key]
        shard_counts[shard] += group_counts[key]

    payload = {
        "schema": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "k": args.shards,
        "grid": str(args.grid),
        "grid_sha256": sha256(args.grid),
        "done": str(args.done),
        "done_sha256": sha256(args.done),
        "historical_run_ids": len(done),
        "remaining_run_ids": remaining,
        "shard_workers": workers,
        "shard_run_counts": shard_counts,
        "shard_predicted_seconds": [round(x, 6) for x in shard_weights],
        "assignments": assignments,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, args.out)

    print(
        f"[manifest] {len(assignments)} matrices, {remaining} remaining runs -> "
        f"{args.shards} shards"
    )
    print(
        "[manifest] run counts min/median/max = "
        f"{min(shard_counts)}/{sorted(shard_counts)[len(shard_counts) // 2]}/"
        f"{max(shard_counts)}"
    )
    print(
        "[manifest] predicted seconds min/max = "
        f"{min(shard_weights):.1f}/{max(shard_weights):.1f}"
    )
    normalized = [weight / worker for weight, worker in zip(shard_weights, workers)]
    print(
        "[manifest] predicted elapsed seconds min/max = "
        f"{min(normalized):.1f}/{max(normalized):.1f} "
        f"({max(normalized) / min(normalized):.3f}x)"
    )


if __name__ == "__main__":
    main()
