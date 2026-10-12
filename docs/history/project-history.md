# MLDEx / MLDEx — Full Handoff Document

> **Historical working note.** Kept for provenance, not maintained. It records what was
> happening at the time it was written, including plans that changed, paths that no longer
> exist and counts that were later corrected. For the current state read
> [the documentation index](../README.md); for what changed and why, read
> [the changelog](../changelog.md).
>
> MLDEx is **one project and one paper**. Earlier stages described here — a smaller thesis
> analysis and a four-landscape manuscript — are superseded stages of the same study, not
> separate work, and are not cited as prior work anywhere.

Author: Raj · Written: 2026-08-25 · Purpose: let a fresh agent (or a fresh human) with zero
prior context on this conversation pick up this project and continue it correctly.

This is the master reference. It duplicates nothing that's better said elsewhere — it points
to the other docs for depth and exists to be the one file that orients a newcomer: what this
is, what infrastructure exists where, what happened and why, what's true right now, and what
to do next. Read this first; follow its pointers for detail.

---

## 1. TL;DR — current state, as of 2026-08-25

- **The science**: a 580,608-scenario MLDE benchmark (16 protein libraries × 28 embeddings ×
  9 regressors × 4 batch sizes × 4 start sizes × 3 acquisitions × 3 seeds), extending an
  already-largely-reviewed 145k-run paper to test whether its central finding generalizes.
  See §4 and `RESEARCH_STORY.md`.
- **Compute**: ran on TU Dresden (ZIH) until **373,277 / 580,608 runs (64.3%) completed**,
  having spent **~650,000 CPU-hours** against an original ~204,000-hour estimate. Stopped
  deliberately on cost grounds (user decision, see §6). TU Dresden queue is now empty —
  confirmed 0 jobs.
- **Migration**: everything (completed results, 405 GB embedding cache, code, config, envs)
  has been relayed to **Leipzig's `sc.uni-leipzig.de` cluster**, workspace
  `/work2/py61jagu-MLDEX`, because TU Dresden access became unreliable for continued work.
  **Transfer is complete and checksum-verified** (2026-08-25) — `cache`, `data`, `results`,
  `config`, `src`, `envs/esmc`, `envs/slae` all confirmed byte-identical; local staging (422
  GB) has been deleted. See §7.2.
- **Resolved**: the transferred `envs/mldex` was a **broken symlink** pointing at a
  TU-Dresden-only path. **Fixed 2026-08-25** — a real, properly-pinned environment was built
  natively on Leipzig from `environment.yml` and the symlink swapped for it. Every
  sweep-critical package matches the pin exactly. See §7.3 for the one documented deviation
  (`statsmodels`, analysis-only, not sweep-critical) and two false leads resolved along the
  way (a user-site `optuna` shadow, and `torch` deliberately left non-functional since `paul`
  has no GPU and the sweep never imports it).
- **A pre-registered deviation was made**: `gaussian_process` is dropped from all remaining
  campaign work (63.7% of GP scenarios already done, the remaining 36.3% will not be run —
  a real pilot showed GP scenarios individually exceeding 2 hours single-core with zero
  completions). Full reasoning, coverage tables, and worst-case bounds in
  `GP_COVERAGE_ANALYSIS.md`.
- **Manuscript**: a related but separate paper (`MAP/manuscript/`) is mid-revision at
  *Briefings in Bioinformatics*; that reviewer checklist is largely done. See §4.

---

## 2. Infrastructure map

### 2.1 TU Dresden (ZIH) — where the campaign ran, now stopped

Two clusters under one ZIH login, reached only over the university VPN (`eduVPN`,
NetworkManager on the local machine; if TU Dresden hosts stop resolving or connecting while
Leipzig still works, check the VPN first — it silently drops sometimes while the interface
stays "up").

| SSH alias | real host | role |
|---|---|---|
| `tu-barnard2` | `login2.barnard.hpc.tu-dresden.de` | Barnard login node — CPU sweep ran here |
| `tu-barnard1`, `tu-barnard3` | `login{1,3}.barnard.hpc.tu-dresden.de` | other Barnard login nodes |
| `tu-capella1`, `tu-capella2` | `login{1,2}.capella.hpc.tu-dresden.de` | Capella (GPU) — used for the encode phase |
| `tu-dataport2` | `dataport2.hpc.tu-dresden.de` | **rsync-only data mover, no shell.** This is the only way to move bulk data off TU Dresden — every other node has outbound SSH blocked. |
| `tu-alpha`, `tu-alpha2` | `login{1,2}.alpha.hpc.tu-dresden.de` | Alpha cluster (not used for this project) |

ZIH login: `rasi995g`. Workspace: `/data/horse/ws/rasi995g-ALEX_PROJECT` (72-day allocation
at creation; check remaining time with `ws_list` on a login node before it expires).
Slurm accounts used: `p_proteome` (depleted, fairshare fell to ~0.036 after this campaign),
`p_sdslnmrdata` (switched to later, fairshare ~0.167–0.219 when last checked — **verify with
`sshare -U` before trusting it's still usable**, since account depletion is silent: jobs
queue forever instead of failing, which looks identical to a stalled sweep).

Key paths inside the workspace:
```
/data/horse/ws/rasi995g-ALEX_PROJECT/
  mldex/                          the repo (this is the SAME repo as the local/Leipzig copy)
    cache/                        448 (library, representation) embedding matrices, 405 GB
    data/libraries/                16 library CSVs (Norm_Score_1, ddg columns)
    data/structures/               16 PDB files
    data/msa/                      MSAs for venus_rem etc
    results/                       mldex_master.shard*.csv -- the 373,277 completed runs
    envs/mldex -> ../envs/fastbench   SYMLINK, see §7.3
    envs/mldex_incomplete_DO_NOT_USE  the original weak env, do not use
    src/mldex/                     the actual simulation + hpc code
    config/campaign_mldex16.json  the 580,608-scenario grid definition
  envs/fastbench/                 the REAL, verified sweep conda env (torch, sklearn, xgboost, etc)
  envs/esmc/                      separate env for ESM-C (fair-esm and the EvolutionaryScale SDK both claim the module name `esm`, cannot coexist)
  envs/slae/                      separate env for SLAE (torch 2.6/PyG 2.7, ABI-incompatible with the main env's torch 2.5.1/PyG 2.5.0)
```

### 2.2 Leipzig (`sc.uni-leipzig.de`) — where work is moving to

Reached without VPN (plain internet + SSH keys, no university network requirement). ZIH-style
`ws_allocate`/`ws_list` workspace tool is present here too.

| SSH alias | real host | role |
|---|---|---|
| `login1` | `login01.sc.uni-leipzig.de` | primary login node, submits jobs |
| `login2` | `login02.sc.uni-leipzig.de` | secondary login node |
| `export` | `export01.sc.uni-leipzig.de` | data-transfer node (uses `~/.ssh/id_ed25519_SC` specifically — a different key than the other Leipzig hosts) |
| `export2` | `export02.sc.uni-leipzig.de` | secondary transfer node |

Leipzig login: `py61jagu`. Workspace: `/work2/py61jagu-MLDEX` (allocated 30 days from
2026-08-24, 6 extensions available — **renew with `ws_allocate -F work_new MLDEX <days>`
before it expires or the whole transfer is lost**). Slurm account: `iwe` (confirmed by user;
a second account `medfak` also exists but was not chosen). Both accounts show `Def QOS:
normal`, but the `paul` partition enforces `QoS=paul` regardless (`MaxTRESPU: billing=4500`,
i.e. roughly 1,524 concurrent cores per user — 640-core requests fit comfortably under this).

Partitions found via `sinfo`:
```
paul       32 nodes, 128 cores (2x AMD EPYC 7713, 64c each), 512 GB RAM, NO GPU  <- CPU sweep target
paula      12 nodes, same CPUs + 8x Tesla A30 GPU each
clara      31 nodes, mixed V100/RTX2080Ti GPU nodes
polaris    10 nodes, smaller/older, no GPU
sirius      1 node, 6 TB RAM, no GPU
t3000      36 nodes, small/old, no GPU
gpu-l40s    a few L40S GPU nodes
```
`paul` is the right target for the sweep phase: encoding is already complete, so no GPU is
needed, and it has by far the most CPU capacity of the no-GPU partitions. **Paul's node
topology is dual-socket, 2 NUMA domains (cores 0–63 = socket/NUMA 0, 64–127 = socket/NUMA 1)
— see §5.5 for why this matters for worker-count tuning.**

Key paths inside the workspace (mirrors the TU Dresden layout by design):
```
/work2/py61jagu-MLDEX/
  cache/                 embedding matrices -- VERIFY complete before trusting, see §7.2
  data/                  library CSVs, structures, MSAs -- confirmed complete
  results/               mldex_master.shard*.csv, the 373,277 completed runs -- confirmed complete
  config/                campaign_mldex16.json + pilot_grid_full.json
  src/mldex/             the code -- kept current via direct pushes, not just the relay
  envs/
    mldex -> ...fastbench   BROKEN SYMLINK, see §7.3 -- do not trust
    mldex_incomplete_DO_NOT_USE   copied over, irrelevant, ignore
    pilot/                 FRESH env built natively on Leipzig, used for the one real pilot so far. Has version drift vs environment.yml -- see §7.3
    esmc/, slae/           confirmed complete via checksum
  gp_coverage.json        raw per-cell GP coverage data behind GP_COVERAGE_ANALYSIS.md
  pilot_results*.csv      the (empty/failed) AAV2 pilot output -- see §6.4
  bench_*.py, *.sbatch    the bandwidth-sweep benchmark scripts, see §6.3
```

### 2.3 Local machine — its role

Not a compute resource for this project; it's the **relay point** between the two clusters,
because neither cluster can reach the other directly (TU Dresden blocks outbound SSH from
every node except a shell-less rsync-only data mover; Leipzig has no registered key on TU
Dresden's side). All cross-cluster transfer goes: TU Dresden (`tu-dataport2`, over VPN) →
local disk staging → Leipzig (`export`/`login1`, no VPN needed).

Local disk note: the root partition (`/`) was at 99% full (17 GB free) when this transfer
started — **do not stage large transfers there**. Staging used `/media/iwe47/data`, which has
~2.2 TB free. The repo itself lives at
`/media/iwe47/data/ALEX_MT/py61jagu-ALEX_PROJECT/mldex` locally (this is the copy the docs in
this repo, including this one, were written into and from which they were pushed to Leipzig).

---

## 3. Model / compute environment reference

This project used ordinary CLI tool access (SSH, rsync, Slurm) — no special model API calls
of its own. Where "model" matters, it means the **regressors and embeddings inside the MLDE
simulation itself**, not an LLM:

- **9 regressors**: `linear, ridge, elastic_net, svr, gaussian_process, rf, lightgbm,
  xgboost, mlp`. `gaussian_process` is now excluded from remaining work — §6.4.
- **28 representations**: one-hot, 5× BLOSUM variants, Georgiev, ESM2, ESM-C (per-library
  layer-swept — see `mldex_layer.json` / `config/esmc_layers.json`), ProtT5/ProstT5, Ankh,
  SaProt, ProSST, VenusREM, ProteinMPNN probabilities, SLAE (structural), plus `site:`/
  `delta:` mutation-restricted variants of several of the above.
- **3 acquisitions**: `greedy, ei (expected improvement), random`.
- Full factor list and exact levels: `config/factors.yaml`, `config/campaign_mldex16.json`.

---

## 4. What this project actually is (science)

Full story in **`RESEARCH_STORY.md`** — read that for the actual scientific argument. One
paragraph here for orientation:

This is three studies in one arc. A small original thesis (2,360 runs) found an apparent
"winner" configuration via naive win-counting. A confirmatory re-execution at 145k-run scale
(**`MLDEx-145k`**, 4 libraries — this is the paper now mid-revision at *Briefings in
Bioinformatics*, source in `MAP/manuscript/shared/`) found that claim mostly dissolves under
rigorous statistics: almost nothing is separable pooled, win-counting was itself confounded
by library difficulty, and the paper's actual contribution became a demonstration that
**configuration-effect magnitude depends on reporting convention as much as on the method**.
**MLDEx** (this campaign, 580,608 runs, 16 libraries, pre-registered in
`preregistration.md`) is the stress test: does that finding — library-dependent,
convention-dependent effects — hold up at 4× the library diversity? That's what's 64.3%
complete.

---

## 5. Chronological narrative — what happened and why

### 5.1 Encoding (complete, not touched since)

All 16 libraries × 28 representations = 448 embedding matrices were encoded and cached
(694 GB by `du`, 405 GB by `rsync`'s byte accounting — the difference is filesystem block
overhead). Every matrix was validated (shape, row count, finiteness, non-degeneracy) before
the sweep began. This included a per-library ESM-C best-layer sweep (the published corpus's
4-library layer choice does not generalize — verified empirically) and SLAE structural
embeddings (a separate GPU env due to a torch/PyG ABI conflict with the main env).

### 5.2 Sweep launch and the bugs found on Barnard

In order, each one caught **before** it could waste the full campaign's budget, by running a
pilot shard first each time:

1. **Memory bug**: predicting over a pool via `X[pool]` (fancy-indexing a memmap)
   materialised a full in-RAM copy per worker — 19.2 GB for the widest matrix. Fixed with a
   lazy, block-wise `_PoolView` in `src/mldex/simulation/mlde.py`; proven bit-identical
   output across every regressor and acquisition before trusting it.
2. **Sharding bug**: `run.sbatch` parsed `--shard` for its own logging/status file but never
   actually passed it to the campaign code — every allocation was running the *entire*
   580,608-scenario grid. Fixed, and caught by a pilot shard reading `580608 remaining`
   instead of the expected `~7776`.
3. **Load imbalance**: some shards were projected at 46–82 hours against an ~11-hour
   aggregate-compute floor. Rebalanced via a `MLDEX_SUBSHARD` mechanism that splits one
   straggler shard's *own* scenarios by run-id hash, proven to exactly partition the parent
   (zero overlap, zero loss) before use.
4. **Sub-sharding regression**: sub-sharded jobs lost the memory-locality assumption that
   made `MLDEX_MATRIX_CACHE_MAX=3` safe (their runs scatter across all of a parent's
   matrices instead of one at a time), causing 23 OOM deaths reported as `ERROR code=1`
   (not `OUT_OF_MEMORY` — Slurm only marks that state when the *batch step* is killed, not a
   *worker*, so this undercounted real OOMs by 4×). Fixed with `MLDEX_MATRIX_CACHE_MAX=1` on
   sub-shards specifically.
5. **A ZIH-wide maintenance outage** killed the whole queue; `--requeue` mostly brought jobs
   back automatically. A watchdog script (`tools/watchdog.sh`) relaunches anything that
   didn't, seeded from its own partial CSV so nothing already-completed is redone. **Refuses
   to act while any job is PENDING**, because a pending job's assignment is unreadable from
   its (nonexistent) log, and treating "queued" as "dead" would launch duplicates.
6. **`p_proteome` account fairshare** collapsed (~0.036) after this campaign's spend;
   switched to `p_sdslnmrdata`.

Full detail with exact numbers for every one of these: `CHANGES.md`, chronological.

### 5.3 The cost blowout and the stop decision

At 64.3% complete, real spend was ~650,000 CPU-hours (~1.74 CPU-h/run measured) against an
original ~204,000-hour estimate — a ~5× miss, because the cost model sized work by matrix
dimensions and never captured per-cycle inference cost over the pool, which for the biggest
libraries (HIS7, GB1pairs, AAV2, all 500k+ variant pools) dominates. **User decision:
stop now, keep the 373,277 completed runs** rather than continue toward a projected
~1,000,000+ CPU-hour total. This is a valid, large, pre-registered partial dataset, not a
failure — see `PROJECT_STATUS.md` for the full reasoning at the time.

### 5.4 Why the diagnosis mattered: memory bandwidth, not compute

Barnard's PIKA monitoring showed high CPU occupancy (~92–95%) *alongside* low IPC (~0.7,
falling), memory bandwidth pinned at its ceiling (140–160 GB/s), and FLOPS collapsing as the
workload moved into the wide matrices. **The campaign was memory-bandwidth-bound, not
compute-bound** — cores were busy *waiting*, not computing, and CPU-hour billing charges for
wall-clock × cores regardless of which. This diagnosis directly motivated §5.5.

### 5.5 The Paul-vs-Barnard bandwidth benchmark

A synthetic proxy benchmark (`bench_worker.py` + `bench_sweep.py` — a shared-memory
block-wise streaming dot-product, deliberately shaped like the real `_PoolView` access
pattern) was run on both clusters' full compute nodes:

```
                    peak throughput    best cpu-h per Mrows
Paul   (2 NUMA nodes)    570.6 GB/s          0.0006
Barnard (8 NUMA nodes)    42.0 GB/s          0.0473
```

**Paul's peak bandwidth is ~13.6× Barnard's**, and even Paul's *worst*-tuned point beats
Barnard's *best*-tuned point by ~22× in CPU-hour cost per unit of work. This is a genuine
hardware finding (Barnard's Intel Xeon Platinum 8470 has a much more fragmented 8-domain NUMA
layout vs Paul's clean 2-domain AMD EPYC layout), not a tuning artifact — though the *exact*
real-workload speedup is unmeasured (the synthetic proxy isn't the real regressor code; only
the per-cycle pool-prediction step should see close to the full benefit, not model
fitting/HPO). On Paul specifically, the efficient operating point is **~24–48 workers on a
single socket/NUMA domain** — past that, efficiency degrades sharply even though wall-clock
throughput keeps climbing to 128 workers, and crossing the NUMA boundary is worse.
**Recommendation, not yet re-validated with real code: many ~24–48-core jobs, not one big
128-core job per allocation.**

### 5.6 The real AAV2 pilot and the GP discovery

A real (not synthetic) pilot — actual `mldex.hpc.campaign` code, actual cached AAV2 matrices,
180 scenarios sampled evenly across the whole config space (`--shard 0/200`, run-mode not
matrix-mode sharding, deliberately, for a representative sample) — was launched on Paul with
38 workers. It **timed out at 2 hours having completed zero of 180 scenarios**, burning 58.7
real CPU-hours. Diagnosis (at zero further cost, using the campaign's own LPT cost-ordering
logic): 14 of the first 15 scenarios in cost order were all `gaussian_process`. Root cause:
GP's O(n³) refit cost, compounding across up to 40 cycles of a growing training set plus
periodic HPO re-tuning. This led directly to the pre-registered deviation in §6.4.

---

## 6. Decisions made, and where they're recorded

| decision | recorded in | date |
|---|---|---|
| Stop the campaign at 64.3%, keep completed data | `PROJECT_STATUS.md`, this doc §5.3 | 2026-08-24 |
| Migrate compute to Leipzig `paul` | this doc §2.2, §7 | 2026-08-24 |
| Charge Leipzig work to Slurm account `iwe` | this doc §2.2 | 2026-08-24 |
| Drop `gaussian_process` from remaining work | `CHANGES.md`, `preregistration.md` §5, `GP_COVERAGE_ANALYSIS.md` | 2026-08-24 |
| (Open) resolve the broken `envs/mldex` symlink before real runs | `CHANGES.md` (last entry) | flagged 2026-08-25, **not yet resolved** |

### 6.4 The GP deviation, summarized (full detail: `GP_COVERAGE_ANALYSIS.md`)

63.7% of GP's 64,512 scenarios are done (41,075); the remaining 23,437 will **not** be run.
Coverage clusters by library (100% on GFP down to 27.5% on AAV2) tracking pool size, not
anything scientific. Zero `(library, n_start, n_gain, seed)` cells have zero GP support, so
nothing is undefined — but the worst-case bound on what the missing data could still do to
GP's own per-library estimate (Table S37's method: `m/(n+m)`, distribution-free) is severe
for the big-pool libraries: **AAV2 72.5 pp, HIS7 69.6 pp** — not footnote-sized. This
threatens per-library GEE fits for those libraries specifically, the regressor-side of the
regressor-vs-representation contrast, and — if extended to this 16-library corpus — the
published paper's calibrated-vs-bootstrap-uncertainty argument, which uses GP as its
well-calibrated reference point. All stated as open limitations, not resolved away.

---

## 7. Exact current state — verify before trusting, things may have moved on

### 7.1 TU Dresden

Confirmed empty queue (0 jobs) as of the last check in this session. 373,277 completed runs
and the full 405 GB cache remain on `/data/horse/ws/rasi995g-ALEX_PROJECT` — **this workspace
has a finite allocation; check `ws_list` on a TU Dresden login node for remaining time before
assuming this data is still there.**

### 7.2 The cross-cluster transfer — RESOLVED, verified, cleaned up (2026-08-25)

A checksummed verify-then-delete script confirmed every directory byte-identical between the
local relay staging and Leipzig: `mldex/cache` (405 GB), `mldex/data`, `mldex/results`,
`mldex/config`, `mldex/src`, `envs/esmc`, `envs/slae`. Two earlier false-positive mismatches
were run down and closed, not ignored:
- `mldex/src` had flagged as different because several source files were pushed to Leipzig
  *directly* from the local repo during later fix cycles, leaving the staged relay copy
  stale by comparison — refreshed from the live repo, re-verified clean.
- `__pycache__` bytecode-cache directories (from local dev-machine Python runs, never part of
  the real source) were polluting the comparison on both sides — deleted from both, excluded
  from the check going forward.

Local staging (`/media/iwe47/data/mldex_relay_staging`, 422 GB) has been **deleted** — nothing
of this project remains on the local machine; everything lives on Leipzig now.

### 7.3 The environment gap — RESOLVED (2026-08-25)

`/work2/py61jagu-MLDEX/envs/mldex` was a symlink to a TU-Dresden-only path and did not
resolve on Leipzig — the real pinned environment never transferred, only the (broken) symlink
did. **Fixed**: built fresh, natively on Leipzig, from `environment.yml` directly (not the
earlier `envs/pilot` substitute, which had real version drift). The symlink was removed and
replaced with the real environment directory.

One documented deviation from the exact spec, in `environment_leipzig.yml`:
- **`statsmodels`**: pin removed (was `0.14.2`, resolved to `0.14.6`). The pinned version's
  conda-forge build on Leipzig requires `scipy<1.16`, incompatible with pinned
  `scipy=1.17.1`. Analysis-only dependency (GEE fits) — never imported by the sweep.

Every sweep-critical package verified to match the pin **exactly**: numpy 2.4.6, scipy
1.17.1, scikit-learn 1.9.0, xgboost 3.0.2, lightgbm 4.6.0, pandas 3.0.3, optuna 4.9.0.
`import mldex` succeeds cleanly through this env with `PYTHONNOUSERSITE=1
PYTHONPATH=.../src`.

Two false leads chased down and closed while fixing this, both worth knowing if re-debugging
this env in future:
- `optuna` appeared to be `4.1.0` when checked casually — a stray `~/.local` user-site
  install shadowing the correctly-installed `4.9.0`. `PYTHONNOUSERSITE=1` (already standard
  in every `.sbatch` script here) resolves it; `conda list` was the tell that the real
  install was correct all along.
- `torch` does **not** import (`libnvJitLink.so.12` missing — a transitively-broken CUDA
  runtime lib for the `cu121` wheel). **Left broken, deliberately**: `paul` has no GPU and
  the sweep never imports torch. Fix this first if this env is ever reused on a GPU partition
  for re-encoding.

Full detail: `CHANGES.md`'s last two entries.

### 7.4 GP coverage

Final, stable — no further GP runs will be produced, so `GP_COVERAGE_ANALYSIS.md`'s numbers
will not change unless a future decision reverses this one.

### 7.5 What's actually ready to resume, right now

§7.2 and §7.3 are both resolved. The exact remaining non-GP count is **183,894**: the revised
maximum is 557,171 completed scenarios (580,608 original minus 23,437 permanently dropped GP),
of which 373,277 were complete at resume time.

Production resumed on Leipzig under account `iwe` on 2026-08-25. The launch uses 80 frozen,
capacity-balanced matrix shards across `t3000`, `paul`, `polaris`, and `sirius`, with ten
pre-queued 48-hour stages per shard. Jobs are named `mldex_prod_<partition>_<shard>`; the 800
initial job IDs span 27345432–27346231. The first 52 production jobs started immediately and
passed initialization without errors; after redundant pilots were cancelled, two Polaris
and all four Sirius first stages were running alongside all 48 t3000 stages. Paul first
stages were queued on priority.

Important t3000 topology correction, applied on 2026-08-26: `t001`–`t004` have 16 cores;
`t005+` have 20. The initial running stages cannot be resized, but 360 queued successors for
shards 6–11 and 14–47 were changed from 16 to 20 CPUs (18 workers). Chains 0, 2, 4, and 5
remain at 16 CPUs so work can still land on the four smaller nodes. The reusable submitter
now requests 16 CPUs for four t3000 shards and 20 for the other 44.

Also on 2026-08-26, Polaris shards 68 and 70 failed on `polaris10` after 96 and 64
checkpointed runs, respectively. Shard 68 reported simultaneous worker `SIGBUS` signals;
shard 70 exited 135 (128 + SIGBUS). Peak RSS was only 14 and 21 GB of 96 GB, so neither was
an OOM. Their existing successors (jobs 27345580 and 27345582) were released from the failed
`afterok` dependencies, and `polaris10` was excluded from all 75 queued Polaris production
jobs. Both remaining chains and saved CSVs are intact.

Resume provenance is frozen in `results/completed_run_ids.csv` (373,277 IDs, SHA-256
`73c4b3184ef2bb53a35969e65975e02fe20a5493a213bed39f5c49fae385fd5d`) and
`config/leipzig_matrix_shards_80.json` (SHA-256
`7f20f2ab8d523b034282f828aefd6a4c0341491b0b1bfc41fe5f2fd92d27bc8a`). New rows go to
`results/leipzig/mldex_remaining.shard<i>of80.csv`. Do not submit a second copy of these
shards or regenerate the manifest while any production job is active.

The historical timing projection in `results/leipzig/runtime_estimate.json` estimates
104,760 remaining core-hours at a median 284.46 seconds per remaining run. After applying
the actual per-shard worker counts and 85% measured CPU efficiency, projected shard time is
19.1–236.4 hours (median 66.8 hours). Partition maxima from the model are 236.4 h on t3000,
167.0 h on Paul, 144.8 h on Polaris, and 120.2 h on Sirius. Because only 28.3% of remaining
runs have an exact historical factor-cell timing match and some first stages are waiting on
priority, use **10–14 calendar days from launch** as the operational estimate, not a precise
deadline. The 20-day pre-queued chain depth covers the projected compute tail.
The timing projection predates the 20-core successor correction, so its t3000 estimate is
conservative once those resized stages begin.

Live revision at 2026-08-26 10:36 CEST: 22,304 of the 183,894 resumed runs were persisted
(12.13%), leaving 161,590. Applying the observed per-model mean wall times to every remaining
run gives approximately 39,823 core-hours and a maximum remaining shard time of 56.9 hours
once scheduled. With five Polaris shards/retries still waiting and scheduler starts centered
on 2026-08-27, the operational completion window is now **2026-08-30 to 2026-09-01**, with
2026-09-02 as a conservative allowance for queue movement. This live estimate supersedes the
pre-launch 10–14-day estimate above.

### 7.6 Workspace expiry and sub-shard resume (2026-09-25)

The Leipzig workspace `/work2/py61jagu-MLDEX` (and the empty `mldex_project`) expired on
2026-09-24 03:20 because it was never extended. The conda env lives inside it, so every
running job crashed at its next CSV write (`ModuleNotFoundError: pandas.io.formats.csvs`)
and its loky workers kept the allocation alive until TIMEOUT. The last saved row is
2026-09-24 03:12; nothing after that reached disk. Both workspaces were restored with
`ws_restore` into freshly allocated ones of the same name (expire 2026-10-25, 6 extensions
left; keeptime after expiry is 90 days). **Extend before 2026-10-25:**
`ws_allocate -x -F work_new MLDEX 30`.

State after restore: 545,074 / 557,171 (97.83%), 12,097 runs left in 26 shards, ~36k
core-hours (runs in the tail cost 1.5–6 h each). Local copy with verified SHA-256:
`backups/leipzig_20260925/` (results, configs, all logs).

Resume layout (jobs `27707001`–`27707418`, 411 = 137 (sub-)shards x 3 stages, `afterany`):
- Frozen done snapshot `results/completed_run_ids_20260925.csv` (545,074 IDs = old index +
  every Leipzig shard CSV), passed as `MLDEX_DONE`. Sub-shards resume ONLY from this plus
  their own CSV, so never rebuild it while jobs run and never change a shard's M mid-flight.
- Plan `config/leipzig_resume_plan_20260925.txt`; submitter
  `src/mldex/hpc/resume_leipzig_cpu.sh` (t3000/paul only). Twelve straggler shards are split
  with `MLDEX_SUBSHARD=j/M` into `mldex_remaining.shard<i>of80.sub<j>of<M>.csv`; job names
  `mldex_prod_<partition>_<i>s<j>`. GB1pairs shards + 74 + the 14 near-finished shards on
  t3000, shards 71/72/75/76 on paul.
- Progress: `PYTHONPATH=src envs/mldex/bin/python tools/leipzig_shard_status.py` (globs the
  sub-shard CSVs too). A final merge must include `*.shard*of80*.csv`.

---

## 8. Index of every other document in this repo

| file | what it's for |
|---|---|
| `RESEARCH_STORY.md` | the actual scientific argument and why this is publishable |
| `PROJECT_STATUS.md` | operational status as of the TU-Dresden-stop decision (2026-08-24, slightly stale now — this doc supersedes it for current state) |
| `GP_COVERAGE_ANALYSIS.md` | full detail behind the GP deviation: coverage tables, worst-case bounds, reasoning |
| `CHANGES.md` | chronological bug/deviation log — every issue found, in the order found, with exact numbers. This is the single most information-dense file in the repo; read it fully before touching the sweep code |
| `preregistration.md` | the formal, dated pre-registration for this campaign (MLDEx / "Story A"), including the GP deviation entry |
| `LAUNCH.md`, `HPC_COMMANDS.txt` | TU-Dresden-era launch runbook; for the active Leipzig resume use `src/mldex/hpc/run_leipzig_cpu.sbatch`, `submit_leipzig_cpu.sh`, and the frozen manifest instead |
| `README.md` | repo-level orientation (check this too, not read in full during this session) |
| `MAP/manuscript/shared/*.tex` | the *Briefings in Bioinformatics* manuscript source (the separate, mostly-finished MLDEx-145k paper) |

---

## 9. If you're an agent picking this up cold, do these in order

1. Read this file fully, then `CHANGES.md` fully — it's long, but every entry exists because
   skipping it once already cost real money or time on this project.
2. Verify §7.1–7.4's facts are still true (things may have changed since 2026-08-25) —
   `ws_list` on both clusters, `squeue --me` on both, `du -sh` on the key directories. §7.2
   and §7.3 were resolved on 2026-08-25; confirm they're still in that state before assuming
   it, especially if any time has passed.
3. Monitor the active Leipzig jobs before doing anything else. Check `squeue --me` for
   `mldex_prod_*`, scan `results/hpc_logs/leipzig/` for tracebacks, and count unique run IDs in
   `results/leipzig/mldex_remaining.shard*of80.csv`. Do not relaunch a shard whose chain is
   queued or running.
