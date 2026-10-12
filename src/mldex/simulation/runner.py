# MLDEx - Parallel, resume-safe grid runner for mldex
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Parallel, resume-safe grid runner for mldex.

Pipeline: (1) encode every (dataset, embedding) library ONCE into the disk cache;
(2) run the full scenario grid in parallel, grouped by (dataset, embedding) so
each cached matrix is loaded once per worker; (3) append results to ONE master CSV.
Each worker is pinned to a single BLAS/OMP thread so N runs pack onto N cores.

Output — a single tidy long CSV (`mldex_master.csv`): one row per MLDE cycle,
with the run's identity + run-level outcome fields denormalised onto every row.
This one file is the single source for every figure (trajectories AND final
success/cycles-to-target are all derivable from it via groupby run_id).

Notes:
    - Pin BLAS/OMP to 1 thread BEFORE numpy is imported, so loky workers (which
    - re-import this module) inherit single-threaded math and pack one run per core.
    - Column order of the master long CSV: identity | run-level (denormalised) |
      per-cycle.
    - Per-worker LRU matrix cache, BOUNDED to avoid OOM. loky reuses workers across
    - worker ever touched (PHOT x PLM ~0.7 GB each) -> 104 workers blew past the node
    - memory limit and got OOM-killed. Scenarios run in build_grid order (grouped by
    - dataset x embedding), so a cache of a few entries keeps a ~100% hit rate within
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import itertools
import json
import time
from functools import lru_cache

import numpy as np
import pandas as pd

from .data import encode_cached
from .mlde import MLDEConfig, run_mlde

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
DEFAULT_CSV = os.path.join(RESULTS_DIR, "mldex_master.csv")

ID_COLS = ["dataset", "embedding", "model", "n_start", "n_gain", "acquisition",
           "seed", "delta_excl", "start", "hpo_every", "run_id"]
RUN_COLS = ["success", "n_cycles_used", "best_score", "target", "final_status", "wall_s",
            "uncertainty_source", "library_max", "n_library"]
CYCLE_COLS = ["cycle", "n_remaining", "best_known_before", "best_known_after",
              "batch_best", "ndcg_at_10", "ndcg_at_50", "top_10_recall",
              "pool_spearman", "best_true_remaining", "normalized_regret"]
MASTER_COLS = ID_COLS + RUN_COLS + CYCLE_COLS


DEFAULT_N_CANCEL = 10


def build_grid(g):
    """Expand a campaign dict into one row per scenario.

    `n_cancel` (the plateau patience, in cycles) is a grid axis so that an arm with a
    different stopping rule can be run without touching the rest of the design. It is
    appended to the run id ONLY when it differs from the default, so every run id in the
    published corpus is unchanged and resume still matches.
    """
    keys = ["dataset", "embedding", "model", "n_start", "n_gain", "acquisition",
            "seed", "delta_excl", "start", "hpo_every", "n_cancel"]
    combos = itertools.product(
        g["datasets"], g["embeddings"], g["models"], g["n_start"], g["n_gain"],
        g["acquisitions"], g["seeds"], g.get("delta_excl", [999.0]),
        g.get("start", ["ddg"]), g.get("hpo_every", [0]),
        g.get("n_cancel", [DEFAULT_N_CANCEL]))
    rows = []
    for vals in combos:
        d = dict(zip(keys, vals))
        d["run_id"] = ("{dataset}|{embedding}|{model}|n{n_start}|g{n_gain}|"
                       "{acquisition}|s{seed}|d{delta_excl}|{start}|h{hpo_every}").format(**d)
        if d["n_cancel"] != DEFAULT_N_CANCEL:
            d["run_id"] += "|c{n_cancel}".format(**d)
        rows.append(d)
    return rows


def _env(name: str, default: str) -> str:
    """Read MLDEX_<name>, falling back to the legacy MLDEX_<name>.

    The predecessor's SLURM scripts export MLDEX_* and are still the reference runbook,
    so both spellings are honoured rather than silently ignoring a variable an operator set.
    """
    return os.environ.get(f"MLDEX_{name}", os.environ.get(f"MLDEX_{name}", default))


from collections import OrderedDict

_MATRIX_CACHE = OrderedDict()
_MATRIX_CACHE_MAX = max(1, int(_env("MATRIX_CACHE_MAX", "2")))


def _load(dataset, embedding):
    """Per-worker LRU-cached matrix load (bounded; see _MATRIX_CACHE note)."""
    key = (dataset, embedding)
    hit = _MATRIX_CACHE.get(key)
    if hit is not None:
        _MATRIX_CACHE.move_to_end(key)
        return hit
    val = encode_cached(dataset, embedding, verbose=False)
    _MATRIX_CACHE[key] = val
    while len(_MATRIX_CACHE) > _MATRIX_CACHE_MAX:
        _MATRIX_CACHE.popitem(last=False)
    return val


def _precompute_caches(grid):
    """Build every (dataset, embedding) cache once, skipping any that fail to
    provision (missing weights/tools) so the campaign still starts and runs the
    rest. Failed cells surface again per-scenario as recorded error rows."""
    for ds in grid["datasets"]:
        for emb in grid["embeddings"]:
            try:
                encode_cached(ds, emb)
            except Exception as e:
                print(f"[precompute] skip {ds} x {emb}: {type(e).__name__}: {e}", flush=True)


def _run_one(sc, n_cycles):
    """Run a single scenario; return the run result incl. per-cycle trajectory."""
    t0 = time.time()
    try:
        _, X, y, ddg = _load(sc["dataset"], sc["embedding"])
        cfg = MLDEConfig(n_start=sc["n_start"], n_gain=sc["n_gain"], seed=sc["seed"],
                         acquisition=sc["acquisition"], model=sc["model"],
                         n_cycles=n_cycles, delta_excl=sc["delta_excl"],
                         start=sc["start"], hpo_every=sc.get("hpo_every", 0))
        r = run_mlde(X, y, ddg, cfg)
        return {**sc, "success": int(r["success"]), "n_cycles_used": r["cycles"],
                "best_score": round(r["best_score"], 6),
                "target": round(r.get("target", float("nan")), 6),
                "final_status": r["status"], "wall_s": round(time.time() - t0, 2),
                "uncertainty_source": r.get("uncertainty_source", ""),
                "library_max": r.get("library_max", float("nan")),
                "n_library": r.get("n_library", 0),
                "start_digest": r.get("start_digest", ""),
                "start_best": r.get("start_best", float("nan")),
                "start_idx_head": r.get("start_idx_head", ""),
                "trajectory": r["trajectory"]}
    except Exception as e:
        return {**sc, "success": 0, "n_cycles_used": 0, "best_score": float("nan"),
                "target": float("nan"), "final_status": f"error:{type(e).__name__}",
                "wall_s": round(time.time() - t0, 2), "uncertainty_source": "",
                "library_max": float("nan"), "n_library": 0, "trajectory": []}


def _to_long_rows(result):
    """Flatten one run result into per-cycle rows (denormalised run-level fields).

    A run with an empty trajectory (error / library too small) still emits one
    sentinel row (cycle 0) so it is recorded and not re-run on resume.
    """
    base = {k: result.get(k) for k in ID_COLS + RUN_COLS}
    traj = result.get("trajectory") or []
    if not traj:
        empty = {c: (0 if c == "cycle" else float("nan")) for c in CYCLE_COLS}
        return [{**base, **empty}]
    rows = []
    for c in traj:
        rows.append({**base, **{col: c.get(col, float("nan")) for col in CYCLE_COLS}})
    return rows


def run_grid(grid, out_csv=DEFAULT_CSV, n_jobs=-1, n_cycles=40, resume=True, precompute=True):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    scenarios = build_grid(grid)
    done = _completed_run_ids(out_csv) if resume else set()
    todo = [s for s in scenarios if s["run_id"] not in done]
    # Longest-processing-time first. Costs here span 4,341x, so the order decides how much
    # of the allocation the tail wastes: at 512 cores a 5,000-task arm runs at 83%
    # utilisation in grid order and 99% longest-first, a 20,000-task arm 95% -> 100%. The
    # full 580k-run grid is near 100% either way, so this matters for the ARMS, not the
    # main campaign. Disable with MLDEX_ORDER=grid.
    try:
        from .cost_model import order_longest_first
        todo = order_longest_first(todo)
    except Exception as e:
        print(f"[campaign] cost-ordering unavailable ({e}); keeping grid order", flush=True)
    print(f"[runner] {len(scenarios)} scenarios, {len(todo)} to run "
          f"({len(done)} already done)")
    if not todo:
        return out_csv

    if precompute:
        _precompute_caches(grid)

    from joblib import Parallel, delayed
    t0 = time.time()
    results = Parallel(n_jobs=n_jobs, backend="loky", verbose=5)(
        delayed(_run_one)(s, n_cycles) for s in todo)
    long_rows = [row for res in results for row in _to_long_rows(res)]
    df = pd.DataFrame(long_rows, columns=MASTER_COLS)
    header = not os.path.exists(out_csv)
    df.to_csv(out_csv, mode="a", header=header, index=False)
    dt = time.time() - t0
    print(f"[runner] ran {len(results)} scenarios ({len(long_rows)} cycle-rows) in "
          f"{dt:.1f}s ({dt/max(1,len(results)):.2f}s/run wall, "
          f"{len(results)/max(dt,1e-9)*60:.0f} runs/min) -> {out_csv}")
    return out_csv


def _append_rows(results, out_csv):
    """Flatten run results to long rows and append to the master CSV."""
    long_rows = [row for res in results for row in _to_long_rows(res)]
    df = pd.DataFrame(long_rows, columns=MASTER_COLS)
    header = not os.path.exists(out_csv)
    df.to_csv(out_csv, mode="a", header=header, index=False)
    return len(long_rows)


def _completed_run_ids(out_csv):
    """Return completed IDs from this shard plus an optional campaign-wide index.

    ``MLDEX_DONE_FILE`` points at a compact CSV containing a ``run_id`` column. It lets a
    new sharding layout skip work recorded across many historical parent/subshard files
    without copying those multi-gigabyte cycle logs into every new output shard.
    """
    done = set()
    done_file = _env("DONE_FILE", "").strip()
    for path in (done_file, out_csv):
        if not path:
            continue
        if path == done_file and not os.path.exists(path):
            raise FileNotFoundError(f"MLDEX_DONE_FILE does not exist: {path}")
        if os.path.exists(path):
            done.update(pd.read_csv(path, usecols=["run_id"])["run_id"].dropna().astype(str))
    return done


@lru_cache(maxsize=4)
def _load_shard_manifest(path):
    with open(path) as fh:
        manifest = json.load(fh)
    return int(manifest["k"]), manifest["assignments"]


def _in_shard(run_id, shard, scenario=None):
    """True if this scenario belongs to shard (i, K).

    Two partitions, chosen with MLDEX_SHARD_BY.

    `run` (default) hashes the run id: shards get equal task COUNTS, and measured on this
    grid equal cost to within 5%, but every shard touches every (library, representation)
    matrix. That is fine on one node and wasteful across many, because each node then
    materialises all 448 matrices instead of a few.

    `matrix` hashes (dataset, embedding) instead, so a whole matrix group lands on one
    shard. Each node holds few matrices and can order its own tasks longest-first without
    thrashing the page cache. Cost balance is coarser -- groups differ in cost -- so prefer
    it when K is small relative to the number of groups.
    """
    if not shard:
        return True
    i, K = shard
    import hashlib
    mode = os.environ.get("MLDEX_SHARD_BY", "run").lower()
    if mode == "matrix" and scenario is not None:
        key = f"{scenario['dataset']}|{scenario['embedding']}"
        manifest_path = os.environ.get("MLDEX_SHARD_MANIFEST", "").strip()
        if manifest_path:
            manifest_k, assignments = _load_shard_manifest(manifest_path)
            if manifest_k != K:
                raise ValueError(
                    f"shard manifest has k={manifest_k}, but requested shard uses K={K}"
                )
            if key not in assignments:
                raise KeyError(f"matrix group is absent from shard manifest: {key}")
            if int(assignments[key]) != i:
                return False
            key = None
    else:
        key = run_id
    if key is not None and int(hashlib.md5(key.encode()).hexdigest(), 16) % K != i:
        return False

    # Optional SECOND-LEVEL split, MLDEX_SUBSHARD="j/M", applied on top of the shard
    # assignment rather than instead of it.
    #
    # `matrix` mode balances by matrix group, and groups differ in cost by ~100x: the
    # GB1pairs/HIS7 wide-descriptor groups (536,962 x 8,960) dominate whichever shard
    # draws them. Measured mid-campaign, the slowest shard needed ~94 h while the
    # aggregate remaining work was only ~11 h of node-time -- an 8x makespan penalty from
    # imbalance alone. Re-running with a different K is NOT a fix: assignment is
    # md5(key) % K, so changing K reshuffles every scenario and discards completed work.
    #
    # Sub-sharding splits one straggler's OWN scenarios M ways by run id, leaving every
    # other shard's assignment bit-identical. Each sub-shard writes its own CSV and
    # resumes from a copy of the parent's, so nothing already computed is recomputed.
    sub = os.environ.get("MLDEX_SUBSHARD", "").strip()
    if sub:
        j, M = (int(x) for x in sub.split("/"))
        if int(hashlib.md5(run_id.encode()).hexdigest(), 16) % M != j:
            return False
    return True


def run_campaign(grid, out_csv=DEFAULT_CSV, n_jobs=-1, n_cycles=40,
                 time_budget_s=None, chunk_size=64, precompute=True, verbose=True,
                 shard=None):
    """Walltime-aware, checkpointing campaign runner for HPC (Barnard) requeue.

    Runs the resume-remaining scenarios in chunks, appending the master CSV after
    EACH chunk so progress survives a kill/requeue. Stops early (returning
    complete=False) once `time_budget_s` is exceeded, so the SLURM script can
    requeue before the walltime limit. On the next launch the resume logic skips
    everything already written. Returns dict(complete, ran, remaining).

    shard=(i, K): run ONLY the 1/K of scenarios hashing to shard i, into this
    shard's own out_csv — so K independent nodes cover the grid in parallel with
    no CSV collisions (merge the shard CSVs afterward). None = the whole grid.
    
    Notes:
        - Streaming dispatch (fixes the ~90% idle PIKA flagged): loky keeps every worker
        - continuously fed from the todo stream and yields each result the instant it
        - finishes, in completion order. No core sits idle waiting for a slow straggler
        - barrier, but tasks dispatch in todo order — which is grouped by
        - (dataset, embedding) — so each worker sees runs of the SAME matrix in a row
        - and hits the LRU cache instead of reloading ~0.7 GB from Lustre every task.
        - workers stalled on disk I/O -> low CPU utilisation. batch_size groups a few
        - slow straggler in a batch can't hold back the fast runs' results / idle cores.
        - release workers promptly on budget stop
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    scenarios = [s for s in build_grid(grid) if _in_shard(s["run_id"], shard, s)]
    done = _completed_run_ids(out_csv)
    todo = [s for s in scenarios if s["run_id"] not in done]
    try:
        from .cost_model import order_longest_first
        todo = order_longest_first(todo)
    except Exception as e:
        if verbose:
            print(f"[campaign] cost-ordering unavailable ({e}); keeping grid order",
                  flush=True)
    if verbose:
        print(f"[campaign] {len(scenarios)} scenarios, {len(todo)} remaining "
              f"({len(done)} done); budget={time_budget_s}s chunk={chunk_size}", flush=True)
    if not todo:
        return {"complete": True, "ran": 0, "remaining": 0}

    if precompute:
        _precompute_caches(grid)

    from joblib import Parallel, delayed
    t0 = time.time()
    ran = 0
    buf = []
    flush_every = max(1, chunk_size)
    # DEFAULT 1, not joblib's 8. With a batch of 8 the whole remaining queue is
    # pre-dispatched in batches, so workers that finish early have nothing left to take
    # while a few grind through batches containing a slow run. Measured on this project at
    # 2 of 10 workers busy and 19% of available core-hours used, with run costs spanning
    # 0.2 s to 280 s. The HPC campaign never set this and ran on the old default throughout,
    # which is consistent with the straggler tail that was worked around by tripling
    # cpus-per-task rather than fixed.
    _bs = max(1, int(_env("BATCH_SIZE", "1")))
    gen = Parallel(n_jobs=n_jobs, backend="loky", verbose=0,
                   batch_size=_bs, return_as="generator_unordered")(
        delayed(_run_one)(s, n_cycles) for s in todo)
    stopped_early = False
    for res in gen:
        buf.append(res)
        ran += 1
        elapsed = time.time() - t0
        budget_reached = time_budget_s is not None and elapsed >= time_budget_s
        # Check the budget for every completed scenario. A long tail can otherwise keep a
        # partial buffer in flight past Slurm walltime and turn a resumable stop into TIMEOUT.
        if len(buf) >= flush_every or budget_reached:
            nbuf = len(buf)
            nrows = _append_rows(buf, out_csv); buf = []
            if verbose:
                print(f"[campaign] +{nbuf} runs ({nrows} rows), "
                      f"{ran}/{len(todo)} this session, {elapsed:.0f}s", flush=True)
            if budget_reached:
                stopped_early = True
                break
    if buf:
        _append_rows(buf, out_csv)
    if stopped_early:
        try:
            gen.close()
        except Exception:
            pass
    remaining = len(todo) - ran
    if time_budget_s is not None and remaining > 0:
        print(f"[campaign] time budget reached; {remaining} scenarios remain -> requeue",
              flush=True)
    return {"complete": remaining == 0, "ran": ran, "remaining": remaining}


def _run_level(csv):
    """One row per run (run-level fields are constant across a run's cycle rows)."""
    df = pd.read_csv(csv)
    return df.sort_values("cycle").drop_duplicates("run_id", keep="last")


def summarize(csv=DEFAULT_CSV):
    runs = _run_level(csv)
    print("\n=== success ratio by embedding ===")
    print(runs.groupby("embedding")["success"].mean().round(3).sort_values(ascending=False).to_string())
    print("\n=== success ratio by model ===")
    print(runs.groupby("model")["success"].mean().round(3).sort_values(ascending=False).to_string())
    print("\n=== success ratio by acquisition ===")
    print(runs.groupby("acquisition")["success"].mean().round(3).sort_values(ascending=False).to_string())
    print(f"\nmean wall/run: {runs['wall_s'].mean():.2f}s | total runs: {len(runs)}")


LIGHT_DEMO = dict(
    datasets=["YAP1"],
    embeddings=["one_hot", "georgiev", "physchem", "integer"],
    models=["ridge", "rf", "knn", "extra_trees", "hist_gbr"],
    n_start=[100, 500], n_gain=[20, 50], acquisitions=["greedy"],
    seeds=[42, 43, 44], delta_excl=[999.0], start=["ddg"], hpo_every=[0],
)

DEMO_GRID = dict(
    datasets=["YAP1", "RASK"],
    embeddings=["one_hot", "georgiev", "physchem", "integer"],
    models=["ridge", "rf", "knn", "extra_trees", "hist_gbr"],
    n_start=[100, 500], n_gain=[20, 50], acquisitions=["greedy", "ei"],
    seeds=[42, 43, 44], delta_excl=[999.0], start=["ddg"], hpo_every=[0],
)


def main(argv=None):
    ap = argparse.ArgumentParser(description="mldex parallel MLDE grid runner")
    ap.add_argument("--demo", action="store_true", help="light sub-minute showcase grid")
    ap.add_argument("--full-demo", action="store_true", help="fuller grid (YAP1+RASK, +EI)")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--n-cycles", type=int, default=40)
    ap.add_argument("--out", default=DEFAULT_CSV)
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args(argv)
    if args.summarize:
        summarize(args.out); return 0
    grid = DEMO_GRID if args.full_demo else LIGHT_DEMO
    run_grid(grid, out_csv=args.out, n_jobs=args.n_jobs, n_cycles=args.n_cycles)
    summarize(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
