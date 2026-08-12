#!/usr/bin/env bash
# ============================================================================
# Launch the campaign on TU Dresden ZIH. Because the ZIH clusters are SEPARATE
# Slurm instances (Capella GPU vs Barnard CPU) with their OWN login nodes, you
# cannot sbatch one from the other and cross-cluster --dependency does NOT work.
# So the campaign is TWO phases, gated by the shared 'horse' workspace, not by a
# Slurm dependency:
#
#   PHASE 1 (on a Capella login node):   build every embedding cache (GPU)
#       export FASTBENCH_CONDA_ENV=/data/horse/ws/rasi995g-ALEX_PROJECT/envs/mldex
#       bash src/mldex/hpc/submit_campaign.sh          # -> submits encode.sbatch
#
#   PHASE 2 (on a Barnard login node, AFTER phase 1 finishes):  CPU sweep
#       export FASTBENCH_CONDA_ENV=/data/horse/ws/rasi995g-ALEX_PROJECT/envs/mldex
#       SKIP_ENCODE=1 bash src/mldex/hpc/submit_campaign.sh   # -> submits run.sbatch (self-chaining)
#
# This script auto-detects which login node you are on and submits the right
# phase. Caches live in src/mldex/cache/*.npz on the shared workspace, visible
# from both clusters.
#
# Options via env:
#   FASTBENCH_GRID=my.json   use a custom grid
#   SKIP_ENCODE=1            skip phase 1 (caches already built) -> submit the sweep
#   PREFLIGHT_ONLY=1         just print the preflight and exit
#   FASTBENCH_CLUSTER=capella|barnard   override cluster autodetection
#   FORCE_RUN=1             submit the sweep even if caches look missing
#   SHARDS=K                split the sweep across K Barnard nodes (default 20)
#
# Multi-node by default: PHASE 1 encodes on 5 Capella GPUs (array in encode.sbatch),
# PHASE 2 sweeps on 20 Barnard nodes (SHARDS=20). After all sweep shards finish:
#   python -m mldex.hpc.campaign --merge     # -> one mldex_master.csv
# ============================================================================
set -euo pipefail
cd "$(git rev-parse --show-toplevel 2>/dev/null || echo .)"

# Use the env's interpreter EXPLICITLY (no `conda activate` — unreliable with two
# condas on PATH and under `set -u`). PATH prepend makes env binaries (foldseek) win.
PY="python"
if [ -n "${FASTBENCH_CONDA_ENV:-}" ]; then
  if [ ! -x "$FASTBENCH_CONDA_ENV/bin/python" ]; then
    echo "ERROR: FASTBENCH_CONDA_ENV=$FASTBENCH_CONDA_ENV is not a built conda env."
    echo "Build it first (one-time, ~a few GB of downloads; login node is fine):"
    echo "    bash environment.yml \"$FASTBENCH_CONDA_ENV\" cu124"
    echo "(use 'cpu' instead of 'cu124' for a sweep-only env). See src/mldex/env/README.md."
    exit 1
  fi
  export PYTHONNOUSERSITE=1     # keep ~/.local out; use the pinned env
  export PATH="$FASTBENCH_CONDA_ENV/bin:$PATH"
  PY="$FASTBENCH_CONDA_ENV/bin/python"
else
  echo "WARN: FASTBENCH_CONDA_ENV not set — using the current env for the preflight."
  echo "      Build the pinned env with environment.yml before submitting."
fi
echo "[submit] python = $("$PY" -c 'import sys; print(sys.executable)')"

# Never submit into a half-built env: the stack must actually import first.
if ! "$PY" -c "import numpy, pandas, sklearn, scipy, joblib" 2>/dev/null; then
  echo "ERROR: $PY is missing core deps (numpy/pandas/sklearn/scipy/joblib)."
  echo "The env build likely failed part-way. Rebuild, then retry:"
  echo "    bash environment.yml \"${FASTBENCH_CONDA_ENV:-<prefix>}\" cu124"
  echo "Not submitting any jobs."
  exit 1
fi

echo "### PREFLIGHT ###########################################################"
"$PY" -m mldex.hpc.campaign --preflight ${FASTBENCH_GRID:+--grid "$FASTBENCH_GRID"} || true
echo "### ESTIMATE ############################################################"
"$PY" -m mldex.hpc.campaign --estimate ${FASTBENCH_GRID:+--grid "$FASTBENCH_GRID"} || true
echo "########################################################################"

if [ "${PREFLIGHT_ONLY:-0}" = "1" ]; then
  echo "PREFLIGHT_ONLY set — not submitting."; exit 0
fi

# --- which ZIH cluster is this login node? (Capella=GPU/encode, Barnard=CPU/sweep) ---
CLUSTER="${FASTBENCH_CLUSTER:-}"
if [ -z "$CLUSTER" ]; then
  HOST="${SLURM_CLUSTER_NAME:-$(hostname -f 2>/dev/null || hostname)}"
  case "$HOST" in
    *capella*) CLUSTER="capella" ;;
    *barnard*) CLUSTER="barnard" ;;
    *alpha*)   CLUSTER="alpha"   ;;
    *)         CLUSTER="unknown" ;;
  esac
fi
echo "[submit] detected cluster: $CLUSTER (host=$(hostname))"

CACHE_DIR="src/mldex/cache"
n_caches() { ls -1 "$CACHE_DIR"/*.npz 2>/dev/null | wc -l | tr -d ' '; }

# ---------------------------------------------------------------------------
# PHASE 1 — encode (GPU) on Capella
# ---------------------------------------------------------------------------
if [ "${SKIP_ENCODE:-0}" != "1" ]; then
  if [ "$CLUSTER" != "capella" ] && [ "$CLUSTER" != "alpha" ]; then
    echo "ERROR: encode needs a GPU cluster but you are on '$CLUSTER'."
    echo "  Log into a Capella login node and rerun this script, OR"
    echo "  if the caches are already built, rerun here with SKIP_ENCODE=1."
    exit 1
  fi
  ENC_ID=$(sbatch --parsable src/mldex/hpc/encode.sbatch)
  echo "[submit] PHASE 1 encode array (capella): $ENC_ID  (5 parallel GPU shards -> one shared cache)"
  echo "[submit] watch:  squeue --me       # all 5 array tasks must finish"
  echo "[submit] when it finishes (caches in $CACHE_DIR/*.npz), start PHASE 2 on Barnard:"
  echo "         ssh login1.barnard  &&  cd $(pwd)"
  echo "         export FASTBENCH_CONDA_ENV=$FASTBENCH_CONDA_ENV"
  echo "         SKIP_ENCODE=1 bash src/mldex/hpc/submit_campaign.sh"
  exit 0
fi

# ---------------------------------------------------------------------------
# PHASE 2 — CPU sweep on Barnard (self-chaining; NO cross-cluster dependency)
# ---------------------------------------------------------------------------
if [ "$CLUSTER" = "capella" ] || [ "$CLUSTER" = "alpha" ]; then
  echo "WARN: you are on a GPU login node ($CLUSTER) but SKIP_ENCODE=1 asks for the"
  echo "      CPU sweep. The sweep belongs on Barnard — log into login1.barnard first."
  echo "      (Continuing anyway; the job will queue on whatever '--partition=barnard' resolves to.)"
fi

NC="$(n_caches)"
if [ "$NC" -eq 0 ] && [ "${FORCE_RUN:-0}" != "1" ]; then
  echo "ERROR: no caches in $CACHE_DIR/*.npz — run PHASE 1 (encode on Capella) first."
  echo "       Override with FORCE_RUN=1 if you know on-the-fly (non-PLM) encodings suffice."
  exit 1
fi
echo "[submit] $NC embedding cache(s) present in $CACHE_DIR"

# 80 allocations x 24 cores = 1,920 cores -> ~4.4 days at the pre-registered 10/hp tuning,
# comfortably inside the 7-day target with room for queue waits between the 1-day legs.
# 60 is the minimum that still fits (5.9 d); below that the target is at risk.
# Each shard gets 580,608/K tasks; keep tasks/core >= 40 (K <= 604) or the tail wastes cores.
K="${SHARDS:-80}"
if [ "$K" -le 1 ]; then
  RUN_ID=$(sbatch --parsable src/mldex/hpc/run.sbatch)
  echo "[submit] PHASE 2 campaign job (barnard): $RUN_ID (self-chains until COMPLETE)"
else
  echo "[submit] sharding the sweep across $K Barnard nodes (parallel):"
  for i in $(seq 0 $((K - 1))); do
    RID=$(sbatch --parsable --export=ALL,MLDEX_SHARD=$i/$K src/mldex/hpc/run.sbatch)
    echo "  shard $i/$K -> job $RID -> mldex_master.shard${i}of${K}.csv"
  done
  echo "[submit] when all shards finish, merge: "
  echo "         python -m mldex.hpc.campaign --merge"
fi
echo "[submit] watch:  squeue --me   |   tail -f results/hpc_logs/*"
echo "[submit] results grow in: results/mldex_master*.csv"
