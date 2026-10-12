# MLDEx / MLDEx — Goal and Current Status

> **Historical working note.** Kept for provenance, not maintained. It records what was
> happening at the time it was written, including plans that changed, paths that no longer
> exist and counts that were later corrected. For the current state read
> [the documentation index](../README.md); for what changed and why, read
> [the changelog](../changelog.md).
>
> MLDEx is **one project and one paper**. Earlier stages described here — a smaller thesis
> analysis and a four-landscape manuscript — are superseded stages of the same study, not
> separate work, and are not cited as prior work anywhere.

Author: Raj · Last updated: 2026-08-24

## The goal

This is the compute campaign behind a master's thesis on **machine-learning-guided
directed evolution (MLDE)**: given a protein and a way to score variants, how do
different combinations of *sequence/structure embedding × regressor × acquisition
strategy* perform at finding high-activity variants in as few experimental "cycles"
as possible?

**MLDEx** is the corpus: 16 protein libraries (from ProteinGym DMS data),
spanning easy to hard fitness landscapes, substitution and combinatorial mutants.

**MLDEx** is the simulation code — a clean rewrite of an earlier, messier codebase
(the original `MAP` / `fastbench` project), restructured for reproducibility:
pinned environments, a documented cost model, resumable HPC jobs, and a `CHANGES.md`
recording every bug found along the way rather than fixing things silently.

The full factorial design is:

```
16 libraries × 28 representations × 9 regressors × 4 n_start × 4 n_gain
  × 3 acquisitions × 3 seeds  =  580,608 scenarios ("runs")
```

Each run simulates one MLDE campaign on one library with one fixed configuration:
start from `n_start` known variants, repeatedly train a model, pick `n_gain` new
variants to "test" via the acquisition strategy, and see how close it gets to the
best variant in the library within a cycle budget.

## What has been done

**Phase 1 — Encoding (complete).** All 16 libraries × 28 representations = 448
(library, representation) embedding matrices are cached (694 GB). This includes
one-hot, BLOSUM, Georgiev, ESM-C (with a per-library best-layer sweep — the
published corpus's layer choice doesn't transfer to the other 12 libraries), and
SLAE structural embeddings (a separate GPU environment, ABI-incompatible with the
main one). Every matrix was validated: right shape, right row count, finite,
non-degenerate.

**Phase 2 — Sweep, on TU Dresden's Barnard cluster.** This is where most of the
real engineering happened. In order:

- Found and fixed a memory bug: predicting over a pool by fancy-indexing a memmap
  (`X[pool]`) materialised a full in-RAM copy per worker — 19.2 GB for the widest
  matrix (GB1pairs). Fixed with a lazy, block-wise `_PoolView`; proven
  bit-identical output across every regressor and acquisition before trusting it.
- Found and fixed a sharding bug: `--shard` was parsed by the launch script but
  never actually passed to the campaign code, so every allocation was silently
  running the *entire* 580,608-scenario grid instead of its 1/80 slice.
- Ran a pilot shard before committing the full allocation (the discipline that
  caught both bugs above cheaply instead of at 80× scale).
- Mid-campaign, some shards were badly imbalanced (one projected 82h vs an
  11h aggregate-compute floor). Rebalanced by sub-sharding stragglers — carefully,
  because a naive re-shard would have discarded completed work. This introduced a
  second bug (sub-sharded jobs lost the memory-cache locality that made the OOM
  guard safe, causing 23 more OOM deaths) — found, fixed, documented.
- A ZIH-wide maintenance outage killed the whole queue; jobs were `--requeue`'d
  and mostly came back on their own. A watchdog script relaunches anything that
  didn't (seeded from its own partial CSV, so nothing already finished is redone).
- The `p_proteome` compute account ran low on fairshare; switched to
  `p_sdslnmrdata`.

**Result: 373,277 / 580,608 runs completed (64.3%)** before the campaign was
stopped — see "Why we stopped," below.

## Why we stopped (2026-08-24)

The original cost estimate for the full campaign was **~204,000 CPU-hours**.
Real measured cost at 64.3% complete: **~650,000 CPU-hours already spent**, i.e.
~1.74 CPU-h per run — and the *remaining* runs skew toward the most expensive
libraries (HIS7, GB1pairs, AAV2 — large variant pools, expensive per-cycle
inference), so finishing the full design was projected at **~1,000,000+
CPU-hours total**, roughly 5× the original budget.

Given that, the decision was: **stop now, keep the 373,277 completed runs**
(safe on disk, a large valid subset of the full design) rather than keep
spending on an estimate that had already proven unreliable multiple times over.

## Where we are right now: cluster migration

TU Dresden (ZIH) access has become unreliable for continued work, so everything
is being moved to the **Universität Leipzig HPC cluster** (`sc.uni-leipzig.de`).

**Target:** `paul` partition — 32 nodes × 128 AMD EPYC cores × 512 GB RAM, no GPU
needed (encoding is already done). Workspace: `/work2/py61jagu-MLDEX` (30 days,
renewable). Billing account: `iwe`.

**In progress:** transferring the completed results (5.6M CSV rows), the 694 GB
embedding cache, and the conda environments off TU Dresden. There's no direct
network path between the two HPC centers, so the transfer relays through the
local workstation (pull from TU Dresden → local staging → push to Leipzig),
with a checksummed verification step before the local staging copy is deleted.

## What's next

1. Finish the transfer and verify it (in progress).
2. **Pilot on Leipzig before committing real compute** — the same discipline
   that caught the OOM and sharding bugs on Barnard. The historical
   1.74 CPU-h/run figure is a blended average that's likely optimistic for the
   remaining, tail-heavy work, and Paul's node shape (128 cores/512 GB) is
   different enough from Barnard's (24 cores/120 GB) that the sharding strategy
   needs to be re-tuned from scratch, not reused.
2. Decide, with real numbers in hand, whether/how to finish the remaining
   207,331 runs to complete the full 580,608-run design, or whether the 64.3%
   subset already collected is sufficient for the thesis.
3. Feed back into the *Briefings in Bioinformatics* manuscript revision
   (separately in progress) — the reviewer checklist there is largely complete;
   remaining items are cosmetic (a Zenodo DOI placeholder, the repo URL, two
   author-check markers).

## Key facts worth remembering

- Do not silently "fix" or paper over a bug — record it in `CHANGES.md`, as has
  been done throughout.
- Every past cost/time estimate on this campaign has been wrong on the low
  side, usually by 2–5×. Treat any single-number estimate as a floor, not a
  forecast, until it's backed by a fresh pilot measurement.
- The completed 373,277 runs and full 694 GB cache are the valuable, hard-won
  asset here — protecting them (verified transfers, checksums before deletion,
  no destructive rebalancing) has been the higher priority over raw speed.
