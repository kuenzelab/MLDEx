# 07 — HPC

The published campaign ran on two Slurm clusters: TU Dresden (Barnard, Capella) and Leipzig
(paul). Nothing here is specific to those sites beyond partition names and accounts, but the
*shape* of the problem — half a million independent jobs with a 200-fold cost spread and a
694 GB feature cache — is what the scripts are built around.

## The pieces

| file | what it does |
|---|---|
| `src/mldex/hpc/campaign.py` | the runner. Everything below is a wrapper around it |
| `encode.sbatch`, `encode_esmc.sbatch`, `encode_slae.sbatch` | build the feature cache, sharded across GPUs |
| `esmc_layer_sweep.sbatch` | choose the ESM-C read-out layer per library, before any campaign |
| `run.sbatch` | one CPU allocation runs one shard, self-requeueing |
| `run_leipzig_cpu.sbatch` | the same for a CPU-only partition, with sub-sharding |
| `run_patience.sbatch` | the patience-free arm |
| `submit_campaign.sh`, `submit_leipzig_cpu.sh` | submit the array and pre-queue the chain |
| `resume_leipzig_cpu.sh`, `recover_leipzig_cpu.sh` | resubmit what did not finish |
| `prefetch_weights.sh` | download every model checkpoint from a node with internet |

`tools/campaign_ops/` holds the bookkeeping that went with them: shard manifests, a
completed-run index, per-shard status, and makespan estimates.

## The pattern

**Shard by work, not by scenario count.** `--shard i/K` splits the grid, but an even split of
*scenarios* is a wildly uneven split of *time*, because cost is dominated by library size ×
representation width. `tools/campaign_ops/build_shard_manifest.py` freezes a load-balanced
mapping instead, and `config/leipzig_matrix_shards_80.json` is the one that was used.

**Requeue on walltime, do not checkpoint.** With `--time-budget-s`, a task stops cleanly
before its walltime and exits **75**; the sbatch treats that as "requeue me". Because a
campaign's `run_id` is its configuration, the requeued task reads its own partial CSV and
continues. There is no checkpoint format to get wrong.

From `run_leipzig_cpu.sbatch`, with the time budget set below the walltime so the task has
room to flush:

```bash
#SBATCH --requeue
: "${MLDEX_TIME_BUDGET_S:=72000}"

python -m mldex.hpc.campaign --grid "$GRID" --out "$OUT" \
    --shard "$MLDEX_SHARD" --time-budget-s "$MLDEX_TIME_BUDGET_S" --no-precompute
rc=$?
[ "$rc" -eq 0 ]  && exit 0                      # shard finished
[ "$rc" -ne 75 ] && exit "$rc"                  # a real failure: do not chain
# rc == 75: out of time, not out of work. Submit the successor, which resumes from $OUT.
```

The `-ne 75` line is the one that matters. A job that chains itself on **any** non-zero exit
turns one bug into eighty jobs reproducing it; chaining only on 75 means a genuine failure
stops at the first shard.

**Pre-queue a chain.** `submit_leipzig_cpu.sh` submits each shard plus a dependency chain
behind it, so a shard that needs ten walltimes does not wait in the queue ten times.

**Gate the submission.** It refuses to run without `CONFIRM=RUN`, refuses if jobs with the
same name are already queued, and requires the completed-run index to exist. All three
guards exist because the corresponding mistake was made.

## Things that went wrong, and what they cost

These are in [changelog.md](changelog.md) in full; the short list is worth reading before
launching anything.

- **`--shard` was parsed but never passed through.** Every allocation silently ran the whole
  580,608-scenario grid instead of its 1/80 slice. Caught by a pilot shard, which is why the
  procedure is: always run one shard before committing the allocation.
- **Fancy-indexing a memmap** materialised a 19 GB in-RAM copy per worker and OOM-killed the
  nodes. Fixed with a lazy block-wise view, proven bit-identical first.
- **Sub-sharding broke cache locality.** Splitting stragglers was correct, but the sub-shards
  no longer ran grouped by `(library, representation)`, so the bounded matrix cache started
  missing and 23 more jobs died. Fixed by lowering `MLDEX_MATRIX_CACHE_MAX` for sub-shards.
- **Walltime sized from completed runs.** The tail of a sweep is the expensive runs by
  construction; sizing tail jobs from the average of what already finished guarantees they
  are killed. Size tail jobs from the **per-run cap**.
- **A site-wide outage** killed the queue. `--requeue` recovered most of it; a watchdog
  relaunched the rest, each seeded from its own partial CSV.

## Weights, offline

Compute nodes usually have no internet. Download every checkpoint first, from a login node:

```bash
bash src/mldex/hpc/prefetch_weights.sh
```

Then set `HF_HUB_OFFLINE=1` on the compute nodes. `bin_to_safetensors.py` converts cached
`pytorch_model.bin` files in place, which some torch/transformers combinations need in order
to load a checkpoint without network access at all.

## Monitoring

```bash
python tools/campaign_ops/leipzig_shard_status.py        # completion per shard
python tools/campaign_ops/estimate_remaining_time.py     # makespan from measured wall times
python -m mldex.hpc.campaign --out <csv> --summarize     # marginal success rates so far
```

Set `MLDEX_ROOT` to the workspace path; the status tool defaults to the path the published
campaign used.
