#!/usr/bin/env bash
# ============================================================================
# mldex — build the SLAE embedding caches (slae / site:slae / delta:slae)
# on GPU, using the SEPARATE slae conda env (torch 2.6 / PyG 2.7). Kept apart
# from encode.sbatch because SLAE is ABI-incompatible with the main env.
#   sbatch src/mldex/hpc/encode_slae.sbatch      # from the Capella login node
# ----------------------------------------------------------------------------
# 4 datasets x 3 embeddings = 12 (dataset, embedding) pairs, one per array task
# (pairs split i/12). Each pair FASPR-builds the mutants (CPU, parallel across
# the task's cores) then SLAE-encodes them (H100). encode_cached skips a cache
# already on disk, so a requeue only does what is left.
#SBATCH --job-name=mldex_encode_slae
#SBATCH --account=p_proteome
#SBATCH --partition=capella
#SBATCH --array=0-11                  # 12 pairs, one GPU each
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
export PYTHONPATH="$SLURM_SUBMIT_DIR:${PYTHONPATH:-}"          # import mldex
export MLDEX_SLAE_CKPT="${MLDEX_SLAE_CKPT:-$SLURM_SUBMIT_DIR/mldex/tools/SLAE/checkpoints/autoencoder_pdb.ckpt}"
export MLDEX_FASPR="${MLDEX_FASPR:-$SLURM_SUBMIT_DIR/mldex/tools/FASPR/FASPR}"
export MLDEX_PDB_DIR="${MLDEX_PDB_DIR:-$SLURM_SUBMIT_DIR/data/structures/pdb}"
export MLDEX_MSA_DIR="${MLDEX_MSA_DIR:-$SLURM_SUBMIT_DIR/data/structures/msa}"
export MLDEX_SLAE_BATCH="${MLDEX_SLAE_BATCH:-8}"       # structures/forward; SLAE's e3nn tensor-product OOMs at 16 on GFP(238aa)/RASK(188aa)
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"  # reclaim the ~24G that fragmented at batch 16
export MLDEX_SLAE_NJOBS="${MLDEX_SLAE_NJOBS:-${SLURM_CPUS_PER_TASK:-14}}"  # parallel FASPR
export MLDEX_SLAE_CROP_A=0                                 # crop is broken -> full-structure encode

GRID="${MLDEX_GRID:-$SLURM_SUBMIT_DIR/src/mldex/hpc/campaign_slae.json}"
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
  echo "[encode_slae] !!! USR1/TERM near walltime -> auto-continuing shard $SHARD_SPEC $(date)"
  [ -n "${PYPID:-}" ] && kill -TERM "$PYPID" 2>/dev/null
  resubmit_task
  exit 0
}
trap on_signal USR1 TERM

echo "========================================================================"
echo "[encode_slae] START $(date) host=$(hostname) shard=$SHARD_SPEC gpu=${CUDA_VISIBLE_DEVICES:-none}"
echo "[encode_slae] env=$SLAE_ENV python=$(command -v python)"
echo "[encode_slae] ckpt=$MLDEX_SLAE_CKPT faspr=$MLDEX_FASPR"
echo "========================================================================"
{ echo "shard=$SHARD_SPEC"; echo "status=RUNNING"; echo "updated=$(date '+%F %T')"; echo "job=$SLURM_JOB_ID"; } > "$STATUS_FILE"

python -m mldex.hpc.campaign --encode-only --shard "$SHARD_SPEC" --grid "$GRID" &
PYPID=$!
wait "$PYPID"
CODE=$?

if [ "$CODE" -eq 0 ]; then
    echo "[encode_slae] === shard $SHARD_SPEC DONE $(date) ==="
    { echo "shard=$SHARD_SPEC"; echo "status=DONE"; echo "updated=$(date '+%F %T')"; } > "$STATUS_FILE"
    exit 0
else
    echo "[encode_slae] shard $SHARD_SPEC exited code $CODE — real error, NOT auto-continuing $(date)" >&2
    { echo "shard=$SHARD_SPEC"; echo "status=ERROR code=$CODE"; echo "updated=$(date '+%F %T')"; } > "$STATUS_FILE"
    exit "$CODE"
fi
