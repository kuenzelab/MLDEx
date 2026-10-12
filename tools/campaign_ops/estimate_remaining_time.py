#!/usr/bin/env python3
# MLDEx - Estimate resumed-campaign makespan from historical run-level wall times
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Estimate resumed-campaign makespan from historical run-level wall times."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mldex.simulation.runner import build_grid


COLS = [
    "run_id", "dataset", "embedding", "model", "n_start", "n_gain",
    "acquisition", "wall_s",
]
LEVELS = [
    ["dataset", "embedding", "model", "n_start", "n_gain", "acquisition"],
    ["dataset", "embedding", "model"],
    ["dataset", "model", "n_start", "n_gain", "acquisition"],
    ["dataset", "model"],
    ["model"],
]


def load_run_level(pattern: str, engine: str) -> pd.DataFrame:
    seen: set[str] = set()
    frames: list[pd.DataFrame] = []
    paths = sorted(glob.glob(pattern))
    for index, path in enumerate(paths, 1):
        if engine == "pyarrow":
            chunks = [pd.read_csv(path, usecols=COLS, engine="pyarrow")]
        else:
            chunks = pd.read_csv(path, usecols=COLS, chunksize=200_000)
        for chunk in chunks:
            chunk = chunk.drop_duplicates("run_id")
            chunk = chunk[~chunk["run_id"].astype(str).isin(seen)]
            if chunk.empty:
                continue
            chunk["run_id"] = chunk["run_id"].astype(str)
            seen.update(chunk["run_id"])
            frames.append(chunk)
        if index % 50 == 0:
            print(f"[estimate] scanned {index}/{len(paths)} files; {len(seen)} runs", flush=True)
    print(f"[estimate] scanned {len(paths)} files; {len(seen)} unique runs", flush=True)
    return pd.concat(frames, ignore_index=True)


def fill_predictions(remaining: pd.DataFrame, historical: pd.DataFrame) -> tuple[pd.Series, int]:
    predicted = pd.Series(np.nan, index=remaining.index, dtype=float)
    exact_coverage = 0
    valid = historical[np.isfinite(historical["wall_s"]) & (historical["wall_s"] > 0)]
    for index, level in enumerate(LEVELS):
        medians = valid.groupby(level, observed=True)["wall_s"].median().rename("candidate")
        keys = pd.MultiIndex.from_frame(remaining[level]) if len(level) > 1 else remaining[level[0]]
        candidate = pd.Series(keys.map(medians), index=remaining.index, dtype=float)
        missing = predicted.isna()
        predicted.loc[missing] = candidate.loc[missing]
        if index == 0:
            exact_coverage = int(predicted.notna().sum())
    predicted = predicted.fillna(float(valid["wall_s"].median()))
    return predicted, exact_coverage


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/mldex_master*.csv")
    ap.add_argument("--grid", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--expect-completed", type=int, default=373_277)
    ap.add_argument("--expect-remaining", type=int, default=183_894)
    ap.add_argument("--efficiency", type=float, default=0.85)
    ap.add_argument("--csv-engine", choices=("c", "pyarrow"), default="c")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    historical = load_run_level(args.results, args.csv_engine)
    if historical["run_id"].nunique() != args.expect_completed:
        raise SystemExit(
            f"completed mismatch: expected {args.expect_completed}, "
            f"found {historical['run_id'].nunique()}"
        )

    grid = json.loads(args.grid.read_text())
    manifest = json.loads(args.manifest.read_text())
    remaining = pd.DataFrame(build_grid(grid))
    remaining = remaining[~remaining["run_id"].isin(set(historical["run_id"]))].reset_index(drop=True)
    if len(remaining) != args.expect_remaining:
        raise SystemExit(
            f"remaining mismatch: expected {args.expect_remaining}, found {len(remaining)}"
        )

    remaining["predicted_wall_s"], exact = fill_predictions(remaining, historical)
    remaining["matrix"] = remaining["dataset"] + "|" + remaining["embedding"]
    remaining["shard"] = remaining["matrix"].map(manifest["assignments"]).astype(int)
    workers = np.asarray(manifest["shard_workers"], dtype=float)
    shard_seconds = remaining.groupby("shard")["predicted_wall_s"].sum().reindex(
        range(manifest["k"]), fill_value=0.0
    )
    shard_hours = shard_seconds.to_numpy() / workers / args.efficiency / 3600.0

    partition_ranges = {
        "t3000": (0, 48), "paul": (48, 68), "polaris": (68, 76), "sirius": (76, 80),
    }
    partitions = {
        name: {
            "shards": hi - lo,
            "mean_hours": float(np.mean(shard_hours[lo:hi])),
            "max_hours": float(np.max(shard_hours[lo:hi])),
        }
        for name, (lo, hi) in partition_ranges.items()
    }
    payload = {
        "historical_runs": int(len(historical)),
        "remaining_runs": int(len(remaining)),
        "exact_cell_coverage_pct": 100.0 * exact / len(remaining),
        "historical_wall_s_median": float(historical["wall_s"].median()),
        "predicted_remaining_wall_s_median": float(remaining["predicted_wall_s"].median()),
        "predicted_core_hours": float(remaining["predicted_wall_s"].sum() / 3600.0),
        "efficiency": args.efficiency,
        "shard_hours_min": float(np.min(shard_hours)),
        "shard_hours_median": float(np.median(shard_hours)),
        "shard_hours_max": float(np.max(shard_hours)),
        "partitions": partitions,
    }
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    print(rendered)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n")


if __name__ == "__main__":
    main()
