# MLDEx - Shared idempotent runner for the local mini-experiments (Parts 4 & 5)
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Shared idempotent runner for the local mini-experiments (Parts 4 & 5).

Provides resume-by-default execution, per-run experiment ``run_config.json``
metadata (the Part-4 schema), embedding-availability gating (PLM combos need
precomputed ``.pt`` files on disk), and post-run validation that the corrected
``cycle_ranking_metrics.csv`` sidecar exists with numeric NDCG — a run that exits
0 but produces a missing/NA sidecar is marked ``failed_validation``.

Experiment metadata lives under ``analysis/run_metadata/<experiment>/<run_id>.json``
and is intentionally separate from the benchmark's own richer ``run_config.json``
(written inside each run dir and consumed by the aggregate scripts), so the two
never collide.
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = REPO_ROOT / "Code"
META_ROOT = REPO_ROOT / "analysis" / "run_metadata"

# Representations that must be loaded from disk (no on-the-fly encoder).
PLM_EMBEDDINGS = {"prost_t5", "mpnn_probs", "esmc_300m", "esmc_600m"}

TERMINAL_STATUSES = {
    "success", "failed_runtime", "failed_scientific", "failed_validation",
    "skipped_existing", "skipped_unavailable",
}


def git_metadata():
    def _try(args):
        try:
            return subprocess.check_output(args, cwd=str(REPO_ROOT), text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except Exception:
            return "unknown"
    return _try(["git", "rev-parse", "HEAD"]), _try(["git", "describe", "--tags", "--always", "--dirty"])


def embedding_available(dataset: str, embedding: str) -> bool:
    """otf encoders are always available; PLM combos need .pt files on disk."""
    if embedding not in PLM_EMBEDDINGS:
        return True
    emb_dir = REPO_ROOT / "Data" / "Embeddings" / dataset / embedding
    return emb_dir.is_dir() and any(emb_dir.rglob("*.pt"))


def benchmark_id(dataset, embedding, model, n_gain, n_start, run) -> str:
    """Reconstruct Code/12's benchmark_ID (r_top_start=0.15, n_cycles=40)."""
    return (f"{dataset}_{embedding}_{model}_nGain{n_gain}_nStart{n_start}"
            f"_ddG_top_start0.15_nCycles40_normedScores_run{run}")


def locate_run_dir(results_sub: Path, bid: str):
    fin = Path(results_sub) / f"fin_{bid}"
    if fin.is_dir():
        return fin, True
    live = Path(results_sub) / bid
    if live.is_dir():
        return live, False
    return None, False


def validate_sidecar(run_dir: Path):
    """A finished run must carry cycle_ranking_metrics.csv with numeric NDCG."""
    p = Path(run_dir) / "cycle_ranking_metrics.csv"
    if not p.exists():
        return False, "cycle_ranking_metrics.csv missing"
    try:
        df = pd.read_csv(p)
    except Exception as e:  # pragma: no cover
        return False, f"unreadable sidecar: {e}"
    if df.empty:
        return False, "empty sidecar"
    ndcg_cols = [c for c in df.columns if c.startswith("ndcg_at_")]
    if not ndcg_cols:
        return False, "no NDCG columns"
    if not df[ndcg_cols].notna().any().any():
        return False, "all NDCG values NA"
    return True, "ok"


def _write_meta(experiment: str, run_id: str, payload: dict) -> Path:
    meta_dir = META_ROOT / experiment
    meta_dir.mkdir(parents=True, exist_ok=True)
    path = meta_dir / f"{run_id}.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    return path


def load_meta(experiment: str, run_id: str):
    path = META_ROOT / experiment / f"{run_id}.json"
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            return None
    return None


def run_one(*, experiment, run_id, build_command, build_args, results_sub, log_dir,
            dataset, embedding, model, n_start, n_gain, seed, acquisition, delta_excl,
            resume=True, dry_run=False, verbose=True):
    """Execute (or resume/skip) one benchmark run; return its terminal metadata dict."""
    commit, describe = git_metadata()
    base = {
        "experiment": experiment, "dataset": dataset, "embedding": embedding,
        "model": model, "n_start": int(n_start), "n_gain": int(n_gain),
        "seed": int(seed), "acquisition": acquisition, "delta_excl": float(delta_excl),
        "run_id": run_id, "git_commit": commit, "git_tag_or_description": describe,
    }
    bid = benchmark_id(dataset, embedding, model, n_gain, n_start, seed)
    base["benchmark_id"] = bid

    # 1) resume on a prior terminal metadata verdict.
    if resume:
        prev = load_meta(experiment, run_id)
        if prev and prev.get("status") in TERMINAL_STATUSES:
            if verbose:
                print(f"  [resume] {run_id}: {prev['status']} -> skip", flush=True)
            return prev

    # 2) skip PLM combos whose embeddings are not on disk.
    if not embedding_available(dataset, embedding):
        payload = {**base, "status": "skipped_unavailable",
                   "reason": f"{embedding} embeddings absent under Data/Embeddings/{dataset}/"}
        _write_meta(experiment, run_id, payload)
        if verbose:
            print(f"  [skip] {run_id}: embedding '{embedding}' unavailable", flush=True)
        return payload

    # 3) resume on an already-finished benchmark dir (fin_*) with a valid sidecar.
    run_dir, is_fin = locate_run_dir(results_sub, bid)
    if resume and is_fin:
        ok, why = validate_sidecar(run_dir)
        payload = {**base, "status": "success" if ok else "failed_validation",
                   "reason": why, "run_dir": str(Path(run_dir).relative_to(REPO_ROOT))}
        _write_meta(experiment, run_id, payload)
        if verbose:
            print(f"  [resume] {run_id}: existing fin_ dir ({payload['status']})", flush=True)
        return payload

    if dry_run:
        payload = {**base, "status": "running", "dry_run": True}
        _write_meta(experiment, run_id, payload)
        return payload

    # 4) launch.
    _write_meta(experiment, run_id,
                {**base, "status": "running", "started_at": datetime.now().isoformat(timespec="seconds")})
    cmd = build_command(*build_args)
    proc = subprocess.run(cmd, cwd=str(CODE_DIR))

    # 5) validate the output.
    run_dir, _ = locate_run_dir(results_sub, bid)
    if proc.returncode != 0:
        status, reason = "failed_runtime", f"benchmark exit code {proc.returncode}"
    elif run_dir is None:
        status, reason = "failed_runtime", "no output directory produced"
    else:
        ok, why = validate_sidecar(run_dir)
        status, reason = ("success", "ok") if ok else ("failed_validation", why)

    payload = {**base, "status": status, "reason": reason,
               "exit_code": proc.returncode,
               "run_dir": str(Path(run_dir).relative_to(REPO_ROOT)) if run_dir else None,
               "finished_at": datetime.now().isoformat(timespec="seconds")}
    _write_meta(experiment, run_id, payload)
    if verbose:
        print(f"  [done] {run_id}: {status} ({reason})", flush=True)
    return payload


def summarise(results):
    """Print a compact status tally for a list of run_one() payloads."""
    from collections import Counter
    tally = Counter(r.get("status") for r in results)
    print("\nRun status tally: " + ", ".join(f"{k}={v}" for k, v in sorted(tally.items())))
    return tally
