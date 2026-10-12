# Launch runbook — MLDEx on TU Dresden ZIH

> **Historical working note.** Kept for provenance, not maintained. It records what was
> happening at the time it was written, including plans that changed, paths that no longer
> exist and counts that were later corrected. For the current state read
> [the documentation index](../README.md); for what changed and why, read
> [the changelog](../changelog.md).
>
> MLDEx is **one project and one paper**. Earlier stages described here — a smaller thesis
> analysis and a four-landscape manuscript — are superseded stages of the same study, not
> separate work, and are not cited as prior work anywhere.

Author: Raj · License: MIT · Target: **whole campaign inside 7 days**

580,608 runs. Two clusters, two phases, independent Slurm, one login at a time — you cannot
`sbatch` across them or use `--dependency` between them. The shared workspace is what gates
phase 2 on phase 1: the sweep refuses to start until the embedding caches exist.

```
workspace   /data/horse/ws/rasi995g-ALEX_PROJECT
account     p_proteome           # p_sdslnmrdata fairshare fell to 0.015; jobs stopped scheduling
encode      Capella   H100, --gres=gpu:1, 14 cpu/gpu, 180 G, 7-day max
sweep       Barnard   24 cpu, 120 G, 1-day legs that self-chain
```

---

## Timing — why 80 shards

| tuning | CPU-hours | 60 shards | **80 shards** | 100 shards |
|---|---|---|---|---|
| 10/hp floor 20 *(pre-registered)* | 203,827 | 5.9 d | **4.4 d** | 3.5 d |
| 5/hp floor 10 *(cheaper, same equalisation)* | 116,811 | 3.4 d | 2.5 d | 2.0 d |

**`SHARDS=80` at the pre-registered tuning hits the 7-day target with ~2.5 days of slack**
for queue waits between the 1-day legs. 60 is the minimum that still fits and leaves little
room. The pre-registered allocation is used; nothing here depends on changing it.

Each shard gets 580,608/80 = 7,258 tasks over 24 cores = **302 tasks per core**. Keep that
above ~40 whatever you change: the previous ESMC arm ran 335 tasks on 96 logical cores — 3.5
per core — and measured 20–42% CPU efficiency for that reason alone.

---

## Phase 0 — once, on the login node

```bash
cd /data/horse/ws/rasi995g-ALEX_PROJECT/mldex
conda env create -f environment.yml && conda activate mldex
pip install -e .
pytest -q                                   # 14 tests, no cluster needed
python tools/build_campaign_grid.py         # must print 580,608 scenarios
python -m mldex.hpc.preflight               # which representations/models load HERE
```

`preflight` is not optional. The predecessor lost 288 runs twice to a regressor that was
missing from the interpreter actually in use, and several PLM checkpoints failed to load on
Capella. Read its output before spending an allocation.

Stage the data (login node has network; compute nodes do not):

```bash
# 16 DMS tables + AF2 structures, pinned release 1.3, MD5s in config/libraries.yaml
rsync -a data/libraries/ $WS/mldex/data/libraries/
rsync -a data/structures/ $WS/mldex/data/structures/
```

## Phase 1 — encode on Capella

```bash
ssh tu-capella
cd $WS/mldex
bash src/mldex/hpc/prefetch_weights.sh      # login node only: compute nodes are offline
sbatch src/mldex/hpc/encode.sbatch          # array, one GPU per shard, resumes on requeue
```

Every learned representation is encoded once per library and cached to disk; the sweep then
needs no GPU. **This is the long pole and it is not yet sized** — the published figure of
1.9 GPU-hours for one 650 M model over four libraries does not extrapolate to HIS7 (496 k
variants) or GB1pairs (537 k). Encode one large library first and measure before requesting
the full allocation.

## Phase 2 — sweep on Barnard

```bash
ssh tu-barnard2
cd $WS/mldex
SHARDS=80 bash src/mldex/hpc/submit_campaign.sh
```

Submits 80 independent chains. Each is hands-off: exits 75 at the budget and submits its own
successor, traps USR1 ten minutes before walltime, requeues on node failure, and stops
cleanly on exit 0. Nothing to resubmit by hand.

```bash
squeue --me                                 # chains alive
cat results/hpc_logs/STATUS.shard*.txt      # per-shard health
seff <jobid>                                # CPU efficiency -- CHECK THIS EARLY
```

**Read `seff` on the first shard that completes a leg.** The previous campaign ran at 19–53%
and nobody looked until afterwards. If it is not comfortably above that, stop and diagnose
rather than burning 80 allocations.

When every chain reports COMPLETE:

```bash
python -m mldex.hpc.campaign --merge        # shard CSVs -> results/mldex_master.csv
```

---

## What is already set, and why — do not "tidy" these

| setting | reason |
|---|---|
| `MLDEX_BATCH_SIZE=1` | joblib's default batch of 8 pre-dispatches the queue; workers that finish early get nothing. Measured at 19% of core-hours. **The old campaign never set this.** |
| `MLDEX_ORDER=lpt` | run costs span ~4,300×; longest-first takes a 5,000-task slice from 83% to 99% utilisation |
| `MLDEX_SHARD_BY=matrix` | each allocation then holds a few of the 448 (library, representation) matrices instead of all of them |
| `MLDEX_MATRIX_CACHE_MAX=3` | the real OOM guard. 27 of 40 shards were OOM-killed at `n_jobs=104` with an unbounded cache |
| `OMP/OPENBLAS/MKL/NUMEXPR=1` | N workers × N BLAS threads oversubscribe and thrash; worth ~10% utilisation |
| workers from `nproc` | `--cpus-per-task` is allocated as *logical* CPUs under hyperthreading; a hand-picked count left half the cores idle |
| 1-day legs | backfill-eligible, so they start sooner than a 7-day leg; the chain covers the rest |
| `--account=p_proteome` | `p_sdslnmrdata` fairshare depleted |

The expansion applies **no stability prefilter** (pre-registration §3.2), which also removes
the memory ceiling that bound the old campaign: with the filter on, `X = X[keep]`
materialises a private in-RAM copy per worker (857 MB for PHOT × ESM2, ~242 GB at 94 workers
against a 240 GB limit). Unfiltered, the memmap stays shared — once per node.

---

## Before you commit 80 allocations

1. `pytest -q` green.
2. `tools/build_campaign_grid.py` prints **580,608**.
3. `preflight` lists every representation and regressor as loadable.
4. Encoding complete for at least one large library, with a measured GPU-hour figure.
5. **One pilot shard**, then `seff` on it.

Only then submit the other 79.
