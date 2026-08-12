#!/usr/bin/env bash
# ============================================================================
# GB1 robustness arm — one Barnard node, self-chaining, abort-gated.
#
# GB1 is NOT a fifth heterogeneity estimate. It has no ddG, so its population is
# constructed by a different rule than the four benchmark libraries (unfiltered,
# uniform seeding) and cannot enter a between-library variance component. It is a
# ROBUSTNESS ARM: it asks whether the convention-dependence and the batch crossover
# survive a change in preprocessing, not merely a change in landscape.
#
#   sbatch src/mldex/hpc/run_gb1.sbatch      # from a Barnard login node
#
# Preconditions are enforced, not assumed: the job aborts before any campaign if the
# staged GB1.csv is not byte-identical to the pilot's, or if the starting draw moved.
# ----------------------------------------------------------------------------
#SBATCH --job-name=mldex_gb1
#SBATCH --account=p_proteome
#SBATCH --partition=barnard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
# Sized to the ENCODING peak, not the campaigns. The flattened descriptors build a
# Python list before the array: one_hot and blosum* are 448 x 20 = 8,960 dims over
# 149,360 variants (5.4 GB as float32, several times that transiently) and OOM'd a
# 40 GB workstation cap. The campaigns themselves mmap the cached .npy and are cheap.
#SBATCH --mem=240G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@600
#SBATCH --output=results/hpc_logs/%x_%j.out
#SBATCH --error=results/hpc_logs/%x_%j.err
# ============================================================================
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p results/hpc_logs

export PYTHONNOUSERSITE=1
if [ -n "${MLDEX_CONDA_ENV:-}" ]; then
  export PATH="$MLDEX_CONDA_ENV/bin:$PATH"
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# Determinism: fix the thread count so BLAS reduction order cannot vary between the
# preflight digest check and the campaigns that follow it in the same job.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

GRID=src/mldex/hpc/campaign_gb1.json
OUT=results/fastbench_gb1.csv
# Without a time budget the campaign runs to completion and never returns 75, so the
# chain below is dead code and Slurm kills the job at the wall instead -- recoverable
# via --requeue, but it discards the chunk in flight. Stop 15 min early and hand off.
export MLDEX_TIME_BUDGET_S="${MLDEX_TIME_BUDGET_S:-85500}"   # 24 h - 15 min

# --- ABORT GATE -------------------------------------------------------------
# md5 of the DERIVED GB1.csv (ef8e5dda...), not of the ProteinGym archive
# (ca1a4d46...) -- they are different files and gating on the wrong one aborts
# unconditionally. Also re-runs the pilot cells and compares start_digest: if the
# environment moved the draw, every downstream number is incomparable to the pilot
# and the job must not start.
echo "[gb1] preflight $(date -Is)"
python -m mldex.hpc.gb1_preflight
if [ $? -ne 0 ]; then
  echo "[gb1] PREFLIGHT FAILED — not starting. Nothing was run."
  exit 1
fi

# --- encode once ------------------------------------------------------------
# Descriptor encodings that exceed memory must be a LOGGED SKIP, not a cgroup kill:
# _precompute_caches already catches per-embedding failures and continues, and the
# skipped cells resurface as recorded error rows per scenario. Note the flat
# descriptors raise OSError(errno 12) rather than MemoryError on some builds, so any
# narrowing of that except-clause must catch both.
echo "[gb1] precompute caches $(date -Is)"   # campaign --encode-only does this too,
# but inline so a SKIP is visible in this log next to the abort gate that precedes it.
python - <<'PY'
import json, time, traceback
from mldex.data import encode_cached
grid = json.load(open("src/mldex/hpc/campaign_gb1.json"))
for emb in grid["embeddings"]:
    t = time.time()
    try:
        _, X, _, _ = encode_cached("GB1", emb, verbose=False)
        print(f"[encode] OK   {emb:22s} {X.shape} {time.time()-t:7.1f}s", flush=True)
    except (MemoryError, OSError) as e:          # errno 12 arrives as either
        print(f"[encode] SKIP {emb:22s} {type(e).__name__}: {e}", flush=True)
    except Exception as e:
        print(f"[encode] SKIP {emb:22s} {type(e).__name__}: {e}", flush=True)
        traceback.print_exc()
PY

# --- campaigns --------------------------------------------------------------
# The master CSV is append-only and finished run_ids are skipped, so a walltime kill
# or a requeue loses at most the cell in flight, never the grid.
echo "[gb1] campaigns $(date -Is)"
# mldex.simulation.runner has no --grid flag; the campaign entry point is the one that
# loads a grid JSON, shards, checkpoints per chunk and honours a time budget.
python -m mldex.hpc.campaign \
    --grid "$GRID" --out "$OUT" --n-jobs 46 --n-cycles 40 --chunk-size 64
rc=$?
echo "[gb1] runner exit $rc $(date -Is)"

# 75 = graceful stop before walltime -> chain a successor leg
if [ $rc -eq 75 ]; then
  echo "[gb1] resubmitting successor leg"
  sbatch "$0"
fi
exit $rc
