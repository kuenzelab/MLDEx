> **Historical working note.** Kept for provenance, not maintained. It records what was
> happening at the time it was written, including plans that changed, paths that no longer
> exist and counts that were later corrected. For the current state read
> [the documentation index](../README.md); for what changed and why, read
> [the changelog](../changelog.md).
>
> MLDEx is **one project and one paper**. Earlier stages described here — a smaller thesis
> analysis and a four-landscape manuscript — are superseded stages of the same study, not
> separate work, and are not cited as prior work anywhere.

================================================================================
MLDEx / MLDEx -- COPY-PASTE COMMAND SHEET
TU Dresden ZIH: encode on Capella (GPU), sweep on Barnard (CPU)
Author: Raj   License: MIT
Target: whole campaign inside 7 days.  580,608 runs.
================================================================================

The conda env lives INSIDE the repo at $REPO/envs/mldex. run.sbatch finds it by
itself, so the batch job needs no `module load` and no `conda activate`.

Two clusters, independent Slurm, one login at a time. You cannot sbatch across
them or use --dependency between them. The shared workspace is the handshake:
the sweep will not start until the encoder has written its caches.


================================================================================
PHASE 0 -- BUILD THE ENV (once, on the Barnard login node)
================================================================================

ssh tu-barnard2

export W=/data/horse/ws/rasi995g-ALEX_PROJECT
export REPO=$W/mldex
export ENVDIR=$REPO/envs/mldex

# conda is a MODULE here, not on PATH
module load Miniconda3/25.5.1-1
source "$(conda info --base)/etc/profile.d/conda.sh"

# Package cache OFF your home quota. Conda defaults to ~/.conda/pkgs and will
# fill a home quota with an env this size.
mkdir -p $W/.conda/pkgs
conda config --add pkgs_dirs $W/.conda/pkgs

cd $REPO
conda env create -f environment.yml -p "$ENVDIR"
conda activate "$ENVDIR"
pip install -e .

  Expect: conda warns that `name: mldex` in the YAML is ignored when -p is
  given. Harmless.
  Expect: 15-30 minutes. Conda on Lustre writes tens of thousands of small
  files; slow is normal, it is not hung.


================================================================================
VERIFY BEFORE SPENDING AN ALLOCATION
================================================================================

cd $REPO
python -c "import mldex, sklearn, xgboost, lightgbm, statsmodels, torch; print('imports OK')"
pytest -q                                  # expect: 16 passed
python tools/build_campaign_grid.py        # MUST print 580,608 scenarios
python -m mldex.hpc.preflight              # which representations/models load HERE

  Do not skip preflight. The predecessor lost 288 runs TWICE to a regressor
  missing from the interpreter that was actually in use, and several PLM
  checkpoints failed to load on Capella.


================================================================================
GPU TORCH (same shared env; a CUDA build still runs on CPU-only nodes)
================================================================================

conda activate "$ENVDIR"
pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu124 --force-reinstall
python -c "import torch; print(torch.__version__, torch.version.cuda)"


================================================================================
PHASE 1 -- ENCODE (Capella, GPU)
================================================================================

ssh tu-capella
export REPO=/data/horse/ws/rasi995g-ALEX_PROJECT/mldex
cd $REPO

bash src/mldex/hpc/prefetch_weights.sh     # LOGIN NODE ONLY: compute nodes are
                                           # offline (HF_HUB_OFFLINE=1)
sbatch src/mldex/hpc/encode.sbatch         # array; one GPU per shard; resumes

  THIS IS THE LONG POLE AND IT IS NOT YET SIZED. The published figure of 1.9
  GPU-hours for one 650M model over four libraries does NOT extrapolate to HIS7
  (496k variants) or GB1pairs (537k). Encode ONE large library first, measure,
  then request the full GPU allocation.

  The sweep needs no GPU once the caches exist.

Watch:
  squeue --me
  tail -f results/hpc_logs/mldex_encode_*.out


================================================================================
PHASE 2 -- SWEEP (Barnard, CPU)
================================================================================

ssh tu-barnard2
cd /data/horse/ws/rasi995g-ALEX_PROJECT/mldex

# --- ONE PILOT SHARD FIRST. Do not submit 80 before reading seff on this. ---
sbatch --export=ALL,MLDEX_SHARD=0/80 src/mldex/hpc/run.sbatch

# let it run, then:
seff <jobid>

  This is the gate. The previous campaign ran at 19-53% CPU efficiency and
  nobody looked until it was over. If the pilot is not comfortably above that,
  STOP and diagnose rather than burning 80 allocations.

# --- then the other 79 ---
SHARDS=80 bash src/mldex/hpc/submit_campaign.sh

  80 shards x 24 cores = 1,920 cores -> ~4.4 days at the pre-registered 10/hp
  tuning, leaving ~2.5 days of slack inside the 7-day target.
  60 shards is the minimum that still fits (5.9 d).
  Each shard: 7,258 tasks over 24 cores = 302 tasks/core.

  RULE: keep tasks/core >= 40. The old ESMC arm ran 335 tasks on 96 logical
  cores -- 3.5 per core -- and measured 20-42% CPU efficiency for that reason
  alone. Over-sharding a small arm costs more than any code fix.

Each chain is hands-off: exits 75 at the budget and submits its own successor,
traps USR1 ten minutes before walltime, requeues on node failure, stops cleanly
on exit 0. Nothing to resubmit by hand.


================================================================================
MONITOR
================================================================================

squeue --me
cat results/hpc_logs/STATUS.shard*.txt
grep -h "\[run\] batch=" results/hpc_logs/*.out | head   # confirm batch=1 order=lpt
grep -h "\[health" results/hpc_logs/*.out | tail -20
seff <jobid>                                             # check EARLY and OFTEN

Cancel everything if needed:
  scancel --me --name=mldex_sweep


================================================================================
FINISH
================================================================================

python -m mldex.hpc.campaign --merge     # shard CSVs -> results/mldex_master.csv
python -c "import pandas as pd; d=pd.read_csv('results/mldex_master.csv',usecols=['run_id']); print(d.run_id.nunique(),'runs')"
  # expect 580,608

Then pull the log back and run the analysis locally:
  make -C src/mldex/analysis tables figures


================================================================================
SETTINGS THAT WERE PAID FOR -- DO NOT "TIDY" THESE
================================================================================

MLDEX_BATCH_SIZE=1        joblib's default batch of 8 pre-dispatches the queue,
                          so workers finishing early get nothing. Measured at
                          19% of core-hours. THE OLD CAMPAIGN NEVER SET THIS.
MLDEX_ORDER=lpt           run costs span ~4,300x; longest-first takes a
                          5,000-task slice from 83% to 99% utilisation
MLDEX_SHARD_BY=matrix     each allocation then holds a few of the 448
                          (library, representation) matrices, not all of them
MLDEX_MATRIX_CACHE_MAX=3  the real OOM guard; 27 of 40 shards were OOM-killed
                          at n_jobs=104 with an unbounded cache
OMP/OPENBLAS/MKL/NUMEXPR=1  N workers x N BLAS threads oversubscribe and
                          thrash; worth ~10% utilisation
workers from `nproc`      --cpus-per-task is allocated as LOGICAL CPUs under
                          hyperthreading; a hand-picked count left half idle
1-day legs                backfill-eligible, so they start sooner than a 7-day
                          leg; the chain covers the rest
--account=p_proteome      p_sdslnmrdata fairshare fell to 0.015 and jobs
                          stopped scheduling

The expansion applies NO stability prefilter (preregistration.md 3.2), which
also removes the memory ceiling that bound the old campaign: with the filter on,
X = X[keep] materialises a private in-RAM copy PER WORKER (857 MB for PHOT x
ESM2, ~242 GB at 94 workers against a 240 GB limit). Unfiltered, the memmap
stays shared -- once per node.


================================================================================
PATHS
================================================================================

workspace   /data/horse/ws/rasi995g-ALEX_PROJECT        (72 days remaining)
repo        $W/mldex
env         $W/mldex/envs/mldex
libraries   $W/mldex/data/libraries/*.csv               16 files
structures  $W/mldex/data/structures/*.pdb              16 files
grid        $W/mldex/config/campaign_mldex16.json   580,608 scenarios
output      $W/mldex/results/mldex_master.shard*.csv
logs        $W/mldex/results/hpc_logs/
account     p_proteome
================================================================================
