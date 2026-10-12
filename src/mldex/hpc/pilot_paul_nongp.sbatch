#!/bin/bash
# MLDEx - Real-workload throughput pilot for the retained MLDEx design on Leipzig paul
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

#SBATCH --job-name=mldex_ngp_pilot
#SBATCH --account=iwe
#SBATCH --partition=paul
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --hint=nomultithread
#SBATCH --distribution=block:block
#SBATCH --output=/work2/py61jagu-MLDEX/results/hpc_logs/%x_%j.out
#SBATCH --error=/work2/py61jagu-MLDEX/results/hpc_logs/%x_%j.err

set -uo pipefail

ROOT=/work2/py61jagu-MLDEX
PY="$ROOT/envs/mldex/bin/python"
OUT="${MLDEX_PILOT_OUT:-$ROOT/results/pilot_cpu_nongp.csv}"
GRID="$ROOT/config/pilot_paul_nongp.json"
PILOT_SHARD="${MLDEX_PILOT_SHARD:-0/200}"
SHARD_I="${PILOT_SHARD%/*}"
SHARD_K="${PILOT_SHARD#*/}"

cd "$ROOT"
mkdir -p results/hpc_logs

export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/src"
export MLDEX_DATA_DIR="$ROOT/data/libraries"
export MLDEX_CACHE_DIR="$ROOT/cache"
export MLDEX_MATRIX_CACHE_MAX=1
export MLDEX_BATCH_SIZE=1
export MLDEX_ORDER=lpt
export MLDEX_SHARD_BY=run
export MLDEX_NJOBS="${MLDEX_NJOBS:-$((SLURM_CPUS_PER_TASK > 2 ? SLURM_CPUS_PER_TASK - 2 : 1))}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo "[pilot] start=$(date --iso-8601=seconds) host=$(hostname) job=$SLURM_JOB_ID"
echo "[pilot] account=$SLURM_JOB_ACCOUNT partition=$SLURM_JOB_PARTITION workers=$MLDEX_NJOBS"
echo "[pilot] grid=$GRID output=$OUT shard=$PILOT_SHARD"

"$PY" -c "import mldex, sklearn, xgboost, lightgbm, pandas, optuna; print('[pilot] imports OK')"

"$PY" -m mldex.hpc.campaign \
  --n-jobs "$MLDEX_NJOBS" \
  --chunk-size 8 \
  --time-budget-s 12600 \
  --out "$OUT" \
  --grid "$GRID" \
  --shard "$PILOT_SHARD"
rc=$?

if [ "$rc" -ne 0 ] && [ "$rc" -ne 75 ]; then
  echo "[pilot] campaign failed rc=$rc" >&2
  exit "$rc"
fi

SHARD_OUT="${OUT%.csv}.shard${SHARD_I}of${SHARD_K}.csv"
"$PY" - "$SHARD_OUT" <<'PY'
import sys
from pathlib import Path

import pandas as pd

p = Path(sys.argv[1])
if not p.exists():
    print("[pilot] no completed scenarios were written")
    raise SystemExit(2)

runs = (pd.read_csv(p)
          .sort_values("cycle")
          .drop_duplicates("run_id", keep="last"))
ok = runs[~runs["final_status"].astype(str).str.startswith("error:")]
cpu_h = ok["wall_s"].sum() / 3600.0
print(f"[pilot] completed={len(ok)} errors={len(runs) - len(ok)}")
print(f"[pilot] wall_s/run median={ok.wall_s.median():.2f} mean={ok.wall_s.mean():.2f}")
print(f"[pilot] measured scenario CPU-hours={cpu_h:.3f}")
print("[pilot] by model")
print(ok.groupby("model")["wall_s"].agg(["count", "median", "mean", "max"]).to_string())
PY

echo "[pilot] end=$(date --iso-8601=seconds) rc=$rc"
exit 0
