#!/usr/bin/env bash
# MLDEx - build the SLAE embedding caches (slae / site:slae / delta:slae)
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

#SBATCH --job-name=mldex_encode_slae
#SBATCH --account=p_proteome
#SBATCH --partition=capella
#SBATCH --array=0-15                  # 48 pairs over 16 GPUs, 3 pairs each
#SBATCH --nodes=1                     # Capella cli_filter requires an explicit node count
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14            # Capella caps 14 cores/GPU; feeds parallel FASPR
#SBATCH --mem=180G
#SBATCH --time=08:00:00              # short so it backfills before maintenance reservations; USR1 auto-continues if a pair needs more
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@600
#SBATCH --output=results/hpc_logs/%x_%A_%a.out
#SBATCH --error=results/hpc_logs/%x_%A_%a.err
# ============================================================================
set -uo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p results/hpc_logs cache

# --- SLAE environment (separate env + tools) ---
WS="${WS:-/data/horse/ws/rasi995g-ALEX_PROJECT}"
SLAE_ENV="${MLDEX_SLAE_ENV:-$WS/envs/slae}"
export PATH="$SLAE_ENV/bin:$PATH"
export PYTHONNOUSERSITE=1
# mldex lives under src/. Every asset path below was wrong in the previous revision:
# `$SLURM_SUBMIT_DIR/mldex/...` resolves to <repo>/mldex/... -- a doubled path segment
# that does not exist -- and the pdb//msa/ subdirectories were never the layout on disk.
export PYTHONPATH="$SLURM_SUBMIT_DIR/src:${PYTHONPATH:-}"      # import mldex
export MLDEX_SLAE_CKPT="${MLDEX_SLAE_CKPT:?set MLDEX_SLAE_CKPT to the SLAE autoencoder checkpoint}"
export MLDEX_FASPR="${MLDEX_FASPR:-$SLURM_SUBMIT_DIR/external/FASPR/FASPR}"
export MLDEX_PDB_DIR="${MLDEX_PDB_DIR:-$SLURM_SUBMIT_DIR/data/structures}"
export MLDEX_MSA_DIR="${MLDEX_MSA_DIR:-$SLURM_SUBMIT_DIR/data/msa}"
export MLDEX_DATA_DIR="${MLDEX_DATA_DIR:-$SLURM_SUBMIT_DIR/data/libraries}"
export MLDEX_CACHE_DIR="${MLDEX_CACHE_DIR:-$SLURM_SUBMIT_DIR/cache}"
# The vendored otf/SLAE encoders read the MLDEX_* names and ONLY those. Exporting
# just the MLDEX_* spellings left the checkpoint unfound and, worse, silently discarded
# the batch-size OOM guard and CROP_A=0 -- so a run that found its checkpoint would then
# have cropped (broken) at a batch size that OOMs. Every MLDEX_SLAE_* below is mirrored.
export MLDEX_PDB_DIR="$MLDEX_PDB_DIR"
export MLDEX_MSA_DIR="$MLDEX_MSA_DIR"
export MLDEX_FASPR="$MLDEX_FASPR"
export MLDEX_SLAE_BATCH="${MLDEX_SLAE_BATCH:-8}"       # structures/forward; SLAE's e3nn tensor-product OOMs at 16 on GFP(238aa)/RASK(188aa)
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"  # reclaim the ~24G that fragmented at batch 16
export MLDEX_SLAE_NJOBS="${MLDEX_SLAE_NJOBS:-${SLURM_CPUS_PER_TASK:-14}}"  # parallel FASPR
export MLDEX_SLAE_CROP_A=0                                 # crop is broken -> full-structure encode

# --- the names the code actually reads ---
export MLDEX_SLAE_CKPT="$MLDEX_SLAE_CKPT"
export MLDEX_SLAE_BATCH="$MLDEX_SLAE_BATCH"
export MLDEX_SLAE_NJOBS="$MLDEX_SLAE_NJOBS"
export MLDEX_SLAE_CROP_A="$MLDEX_SLAE_CROP_A"
export MLDEX_SLAE_CHUNK="${MLDEX_SLAE_CHUNK:-${MLDEX_SLAE_CHUNK:-2000}}"

# 16 libraries x 3 SLAE representations = 48 pairs. The previous default pointed at
# campaign_slae.json -- the legacy 4-library study, and a file that does not exist here.
GRID="${MLDEX_GRID:-$SLURM_SUBMIT_DIR/config/campaign_slae16.json}"
ENC_SCRIPT="${MLDEX_ENCODE_SCRIPT:-$SLURM_SUBMIT_DIR/src/mldex/hpc/encode_slae.sbatch}"
NSHARDS="${MLDEX_ENCODE_SHARDS:-${SLURM_ARRAY_TASK_COUNT:-12}}"
A="${SLURM_ARRAY_TASK_ID:-0}"
SHARD_SPEC="${A}/${NSHARDS}"
STATUS_FILE="results/hpc_logs/STATUS.encode_slae.shard${A}.txt"

RESUBMITTED=0
resubmit_task() {
  # OFF by default: on a preempting/contended partition every TERM spawned a
  # successor -> ~90-job storm. Enable deliberately with MLDEX_AUTO_CONTINUE=1.
  [ "${MLDEX_AUTO_CONTINUE:-0}" = "1" ] || { echo "[encode_slae] auto-continue disabled; exiting on signal"; return 0; }
  [ "$RESUBMITTED" = "1" ] && return 0
  RESUBMITTED=1
  local NEXT
  NEXT=$(sbatch --parsable --array="$A" \
      --export=ALL,MLDEX_ENCODE_SHARDS="$NSHARDS" "$ENC_SCRIPT")
  echo "[encode_slae] >>> auto-continued: successor $NEXT for shard $SHARD_SPEC $(date)"
}
on_signal() {
  echo "[encode_slae] !!! USR1/TERM near walltime on shard $SHARD_SPEC $(date)"
  [ -n "${PYPID:-}" ] && kill -TERM "$PYPID" 2>/dev/null
  resubmit_task
  # Exit NON-zero when nothing was auto-continued. This previously exited 0, so a shard
  # cut off by the walltime mid-encode was recorded COMPLETED with no cache to show for
  # it -- which is exactly how GB1 x slae (11h49m against a 12h wall) went missing while
  # sacct reported success. 75 = "budget exhausted, work unfinished".
  if [ "${MLDEX_AUTO_CONTINUE:-0}" = "1" ]; then exit 0; fi
  { echo "shard=$SHARD_SPEC"; echo "status=TRUNCATED at walltime"; echo "updated=$(date '+%F %T')"; } > "$STATUS_FILE"
  exit 75
}
trap on_signal USR1 TERM

# --- asset gates. Every one of these paths was wrong before; fail here, loudly and
# --- in one second, rather than after a GPU allocation has been spent.
for chk in "MLDEX_SLAE_CKPT:$MLDEX_SLAE_CKPT" "MLDEX_FASPR:$MLDEX_FASPR" "GRID:$GRID"; do
    if [ ! -e "${chk#*:}" ]; then
        echo "[encode_slae] FATAL: ${chk%%:*} does not exist: ${chk#*:}" >&2
        exit 3
    fi
done
if ! python -c "import mldex, SLAE" 2>/dev/null; then
    echo "[encode_slae] FATAL: cannot import mldex+SLAE from $SLAE_ENV (PYTHONPATH=$PYTHONPATH)" >&2
    exit 3
fi

echo "========================================================================"
echo "[encode_slae] START $(date) host=$(hostname) shard=$SHARD_SPEC gpu=${CUDA_VISIBLE_DEVICES:-none}"
echo "[encode_slae] env=$SLAE_ENV python=$(command -v python)"
echo "[encode_slae] ckpt=$MLDEX_SLAE_CKPT faspr=$MLDEX_FASPR"
echo "========================================================================"
{ echo "shard=$SHARD_SPEC"; echo "status=RUNNING"; echo "updated=$(date '+%F %T')"; echo "job=$SLURM_JOB_ID"; } > "$STATUS_FILE"

N_BEFORE=$(ls cache/*slae*.X.npy 2>/dev/null | wc -l)
python -m mldex.hpc.campaign --encode-only --shard "$SHARD_SPEC" --grid "$GRID" &
PYPID=$!
wait "$PYPID"
CODE=$?

N_AFTER=$(ls cache/*slae*.X.npy 2>/dev/null | wc -l)

# A shard whose every pair hit a [skip] still exits 0, so "DONE" previously meant only
# "the process ended". It reported success across all 16 shards while encoding nothing.
#
# CAVEAT: this counts the cache directory globally, so when sibling shards are writing
# concurrently N_AFTER can rise even though THIS shard produced nothing -- it catches a
# whole-array failure reliably and a single-shard one only when the array is quiet. The
# walltime case it cannot see at all is handled by on_signal exiting 75.
if [ "$CODE" -eq 0 ] && [ "$N_AFTER" -le "$N_BEFORE" ]; then
    echo "[encode_slae] shard $SHARD_SPEC produced NO new cache (before=$N_BEFORE after=$N_AFTER)." >&2
    echo "  Every pair was skipped. Check the [skip] lines above -- exiting non-zero so this" >&2
    echo "  is not recorded as a success." >&2
    { echo "shard=$SHARD_SPEC"; echo "status=ERROR no-output"; echo "updated=$(date '+%F %T')"; } > "$STATUS_FILE"
    exit 4
fi

if [ "$CODE" -eq 0 ]; then
    echo "[encode_slae] === shard $SHARD_SPEC DONE (+$((N_AFTER-N_BEFORE)) caches) $(date) ==="
    { echo "shard=$SHARD_SPEC"; echo "status=DONE"; echo "updated=$(date '+%F %T')"; } > "$STATUS_FILE"
    exit 0
else
    echo "[encode_slae] shard $SHARD_SPEC exited code $CODE — real error, NOT auto-continuing $(date)" >&2
    { echo "shard=$SHARD_SPEC"; echo "status=ERROR code=$CODE"; echo "updated=$(date '+%F %T')"; } > "$STATUS_FILE"
    exit "$CODE"
fi
