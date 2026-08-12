#!/usr/bin/env bash
# ============================================================================
# mldex — build ALL embedding caches once (GPU), sharded across GPUs, FULLY
# hands-off. Run BEFORE the CPU sweep so run.sbatch never needs a GPU.
#   sbatch src/mldex/hpc/encode.sbatch          # submit from the Capella login node
# ----------------------------------------------------------------------------
# TU Dresden ZIH, Capella (H100). A 5-way Slurm array splits the (dataset,
# embedding) cache pairs; each task builds pairs a/NSHARDS into the ONE shared
# cache (files, so no merge). Auto-continues until its caches exist:
#   * node failure / preemption: '#SBATCH --requeue' reruns the task (skips done)
#   * walltime kill:             USR1 fires 10 min before the limit -> resubmit this task
#   * normal finish:             DONE marker written -> no resubmit
# encode_cached skips any cache already on disk, so every rerun only does what is
# left — legitimately-unprovisioned embeddings are '[skip]', never a retry loop.
#SBATCH --job-name=mldex_encode
#SBATCH --account=p_proteome         # p_sdslnmrdata fairshare fell to 0.015 and jobs stopped
                                     # scheduling. run.sbatch was switched; this was not, so
                                     # the encode would have queued forever.
##SBATCH --mail-user=rasi995g@mailbox.tu-dresden.de   # TODO: your address, then uncomment
##SBATCH --mail-type=END,FAIL
#SBATCH --partition=capella          # H100 GPU cluster
#SBATCH --array=0-31                 # 32 parallel encode shards (pairs split i/32); each 1 GPU
#SBATCH --nodes=1                     # Capella's cli_filter requires an explicit node count
#SBATCH --gres=gpu:1                 # one H100 per shard (Capella packs up to 4 shards/node)
#SBATCH --cpus-per-task=14           # Capella caps cores at 14 per requested GPU
#SBATCH --mem=180G                   # ~1/4 of the 768 GiB node
#SBATCH --time=7-00:00:00            # 7 days = Capella max; auto-continues (resumes) if needed
#SBATCH --requeue                    # rerun a task on node failure/preempt (resumes via skip-existing)
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@600          # USR1 to the batch shell 600s before walltime
#SBATCH --output=results/hpc_logs/%x_%A_%a.out
#SBATCH --error=results/hpc_logs/%x_%A_%a.err
# ============================================================================
set -uo pipefail    # NOT -e: we handle exit codes for the auto-continue logic

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p results/hpc_logs cache

# --- environment ---
export PYTHONNOUSERSITE=1
: "${MLDEX_CONDA_ENV:=$SLURM_SUBMIT_DIR/envs/mldex}"
export PYTHONPATH="${SLURM_SUBMIT_DIR}/src:${PYTHONPATH:-}"
if [ -x "$MLDEX_CONDA_ENV/bin/python" ]; then
  export PATH="$MLDEX_CONDA_ENV/bin:$PATH"
fi
export HF_HOME="${HF_HOME:-$SLURM_SUBMIT_DIR/.hf_cache}"
export TORCH_HOME="${TORCH_HOME:-$SLURM_SUBMIT_DIR/.torch_cache}"
# Compute nodes have no outbound network: force HF/transformers to use the local
# cache only (weights were prefetched). Without this every from_pretrained tries
# huggingface.co and hangs on a connection timeout, x thousands of runs.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
# Structure/evolutionary encoders read WT PDBs + MSAs provisioned by
# `python -m mldex.structures.organize` into data/structures/{pdb,msa}.
# (Must match mldex.structures defaults; the old paths pointed nowhere ->
# proteinmpnn_probs/prosst/saprot/esm_if1/venus_rem silently [skip].)
# Structures are staged FLAT as data/structures/<LIB>.pdb and MSAs as data/msa/<LIB>.a2m;
# the inherited defaults pointed at data/structures/{pdb,msa}, which do not exist here.
export MLDEX_PDB_DIR="${MLDEX_PDB_DIR:-$SLURM_SUBMIT_DIR/data/structures}"
export MLDEX_MSA_DIR="${MLDEX_MSA_DIR:-$SLURM_SUBMIT_DIR/data/msa}"
export MLDEX_CACHE_DIR="${MLDEX_CACHE_DIR:-$SLURM_SUBMIT_DIR/cache}"
export MLDEX_DATA_DIR="${MLDEX_DATA_DIR:-$SLURM_SUBMIT_DIR/data/libraries}"
export MLDEX_PROSST_DIR="${MLDEX_PROSST_DIR:-$SLURM_SUBMIT_DIR/external/ProSST}"
export MLDEX_PROTEINMPNN_DIR="${MLDEX_PROTEINMPNN_DIR:-$SLURM_SUBMIT_DIR/external/ProteinMPNN}"
export MLDEX_FASPR="${MLDEX_FASPR:-$SLURM_SUBMIT_DIR/external/FASPR/FASPR}"
export FASTBENCH_PDB_DIR="$MLDEX_PDB_DIR"
export FASTBENCH_MSA_DIR="$MLDEX_MSA_DIR"
export FASTBENCH_CACHE_DIR="$MLDEX_CACHE_DIR"
export FASTBENCH_PROSST_DIR="$MLDEX_PROSST_DIR"
export FASTBENCH_PROTEINMPNN_DIR="$MLDEX_PROTEINMPNN_DIR"
export FASTBENCH_FASPR="$MLDEX_FASPR"

ENC_SCRIPT="${MLDEX_ENCODE_SCRIPT:-$SLURM_SUBMIT_DIR/src/mldex/hpc/encode.sbatch}"
# shard count auto-derives from --array size; pinned on any resubmit so a single-task
# rerun still knows K (SLURM_ARRAY_TASK_COUNT would be 1 on a --array=<id> resubmit).
NSHARDS="${MLDEX_ENCODE_SHARDS:-${SLURM_ARRAY_TASK_COUNT:-1}}"
A="${SLURM_ARRAY_TASK_ID:-0}"
SHARD_SPEC="${A}/${NSHARDS}"
STATUS_FILE="results/hpc_logs/STATUS.encode.shard${A}.txt"

RESUBMITTED=0
resubmit_task() {   # resubmit ONLY this shard/task, pinning K
  [ "$RESUBMITTED" = "1" ] && return 0
  RESUBMITTED=1
  local NEXT
  NEXT=$(sbatch --parsable --array="$A" \
      --export=ALL,MLDEX_ENCODE_SHARDS="$NSHARDS" "$ENC_SCRIPT")
  echo "[encode] >>> auto-continued: successor job $NEXT for shard $SHARD_SPEC $(date)"
}
on_signal() {
  echo "[encode] !!! USR1/TERM near walltime -> auto-continuing shard $SHARD_SPEC $(date)"
  [ -n "${PYPID:-}" ] && kill -TERM "$PYPID" 2>/dev/null
  resubmit_task
  exit 0
}
trap on_signal USR1 TERM

echo "========================================================================"
echo "[encode] START $(date) host=$(hostname) shard=$SHARD_SPEC gpu=${CUDA_VISIBLE_DEVICES:-none}"
echo "[encode] caches so far: $(ls -1 cache/*.npz 2>/dev/null | wc -l) | LEGIT: skips existing, no recompute"
echo "========================================================================"
{ echo "shard=$SHARD_SPEC"; echo "status=RUNNING"; echo "updated=$(date '+%F %T')"; echo "job=$SLURM_JOB_ID"; } > "$STATUS_FILE"

python -m mldex.hpc.campaign --encode-only --shard "$SHARD_SPEC" \
    --grid "${MLDEX_GRID:-$SLURM_SUBMIT_DIR/config/campaign_mldeprism16.json}" &
PYPID=$!
wait "$PYPID"
CODE=$?

if [ "$CODE" -eq 0 ]; then
    echo "[encode] === shard $SHARD_SPEC DONE (all its pairs built or skipped) $(date) ==="
    { echo "shard=$SHARD_SPEC"; echo "status=DONE"; echo "updated=$(date '+%F %T')"; } > "$STATUS_FILE"
    exit 0
else
    # encode_only swallows per-pair errors, so a nonzero code = a real python crash
    # (broken env / OOM). Do NOT loop on it. Walltime is handled by the USR1 trap,
    # node failure by --requeue; this branch only fires on a genuine fault.
    echo "[encode] shard $SHARD_SPEC exited code $CODE — NOT auto-continuing (real error) $(date)" >&2
    { echo "shard=$SHARD_SPEC"; echo "status=ERROR code=$CODE"; echo "updated=$(date '+%F %T')"; } > "$STATUS_FILE"
    exit "$CODE"
fi
