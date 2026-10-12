# CHANGES

Migration of the analysis and simulation code into `mldex`, the cleanup pass, and the
reproducibility fixes. Author: Raj · License: MIT

**Provenance.** This is a fresh `git init`. Preserving history from the predecessor
repository was not feasible: the code being migrated is a subset of a tree that also carries
~449k generated result files, a manuscript, and a second dead code base, and a filtered
history would have been a rewrite rather than a preservation. The predecessor is intact and
unmodified at `py61jagu-ALEX_PROJECT/MAP`; the migrated files are byte-identical to its
`analysis/`, `fastbench/` and `fastbench/hpc/` at commit `8fedbb2` before the cleanup pass
below.

---

## 1. Deliberate behaviour changes (Task 4)

These are the only two places where behaviour changed on purpose. Everything else in the
cleanup pass is verified to have left the AST unchanged.

### 1.1 The seed-pool sort is now stable

`mldex.simulation.mlde._select_start`. `start="ddg"` now sorts with `kind="stable"`. The
previous behaviour is reachable as `start="ddg_unstable"` and is retained only because
reproducing the published corpus requires it.

The ddG column is a placeholder zero for most variants — 59% of GFP's seed pool, 99.8% of
PHOT's — so the head of the stability sort is overwhelmingly tied, and which tied variants
entered the pool was decided by numpy's introsort rather than by the data. Measured, not
assumed: varying only the sort kind leaves the pool maximum unchanged on GFP, RASK and PHOT
and moves it from 0.791 to 0.199 of the library maximum on YAP1. Re-running the released
selection on a different numpy build reproduced 2 of 54 (library, n_start, seed) cells.

**Measured cost**, YAP1, 1,152 paired runs: overall success −2.1 pp (95% CI −6.6 to +2.3);
greedy −8.3 pp (−14.2 to −2.4); expected improvement +4.2 pp (−2.4 to +10.8). The direction
is expected — the stable sort seeds from a worse pool and greedy exploits the best score it
has seen.

### 1.2 A global seed is set

`MLDEConfig.global_seed` (default 20260806) seeds `random`, numpy's legacy global state and
`PYTHONHASHSEED` at the top of every run. The published corpus seeded only its per-run
generator, so the regressors and the HPO sampler were unseeded and re-executing a run did
not reproduce it — which is why its archived log, not its code, was the primary artefact.
A run in `mldex` is a function of (config, seed); `tests/test_smoke.py` asserts it.

---

## 2. Bugs found — fixed before migration

All were found and fixed in the predecessor repository during the revision that preceded
this migration, and the fixes are carried in.

| # | bug | consequence |
|---|---|---|
| 1 | `_no_autolayout()` called **itself** in the matplotlib ≥3.6 branch instead of `set_layout_engine("none")` | every main figure hits the recursion limit on any build newer than the 3.5.2 in use; invisible locally because the old build takes the other branch — the exact failure the shim existed to prevent |
| 2 | `17_esmc_layers.py` called `set_layout_engine` unguarded | raises on matplotlib 3.5.2; that figure could not be rebuilt in the analysis environment |
| 3 | Pooling figures plotted **Wilson intervals over the run count** | anticonservative: the runs behind a point are 9 regressors within each of 48 scenarios and share a starting set. Wilson gave 64.7–73.4% where a scenario-cluster bootstrap gives 63.0–75.5% — about a third too narrow. Both are now retained in the released CSV |
| 4 | Figure S3's caption described intervals the figure does not plot | the caption claimed Wilson; the figure has always plotted the cluster bootstrap |
| 5 | `thermal_guard.sh` `SIGSTOP`ped its own process group, **including itself** | froze a campaign for 50 minutes with no log line, because the kill lands before the echo that would record it. The guard now refuses to run in the group it would suspend |
| 6 | Thermal thresholds set for the wrong CPU | 83 °C is inside a Ryzen 9 5900X's normal loaded band (its limit is 90 °C, not the 95 °C the comment cited), so the guard fired continuously and a campaign spent **83.5% of its wall-clock suspended** |
| 7 | `joblib` `batch_size=8` with pre-dispatch | workers that finished got no more work while a few ground through batches containing a slow run: **2 of 10 workers busy, 19% of available core-hours used**. Run costs here span 0.2 s to 280 s |
| 8 | Declared environment incomplete | `statsmodels` and `sentencepiece` are imported by the analysis pipeline and were absent from `MAP.yml`. Both pinned in `environment.yml` |
| 9 | Merging a PHOT-only extension into a pooled row | 48 PHOT clusters against 12 per other library flipped the pooled contrast from −8.7 to +3.8 pp on weighting alone. Pooled now stays on the balanced arm |
| 10 | `differ by by` in the manuscript body | a previous pass recorded this defect as absent; it was present at a different line number |

## 3. Bugs found in the new code, fixed before shipping

Both are in `mldex.landscape.landscape_covariates`, written for this work order.

| bug | consequence |
|---|---|
| epistasis measured as 1−R² of an additive model on a **linear** fitness scale | returns 45 for GB1 — unbounded above, and not comparable across assays that ProteinGym normalises separately. Primary metric is now rank-based (`epistasis_rank`), invariant under any monotone transform; the variance version is retained as a within-library diagnostic only |
| local optima counted over **all** variants | a variant with no measured Hamming-1 neighbour satisfies "≥ every neighbour" vacuously, so GFP reported 63% of its library as locally optimal — a statement about ProteinGym's sampling, not the landscape. Now counted over connected variants, with `connected_fraction` reported beside it |

## 4. Flagged, NOT fixed

Per the work order: flag, don't silently fix.

1. **PHOT cannot supply an epistasis value.** One of its 165,407 multi-mutants has all its
   constituent singles measured — coverage 6×10⁻⁶. This is a property of the assay's design.
   PHOT is excluded from the Story-B covariate model and retained for H1/H2.
2. **Every candidate landscape covariate is collinear in the published corpus.** Epistasis
   with size at Spearman +0.80, epistasis with navigability at +1.00, size with
   seed-to-target at +0.95, budget fraction with size at −1.00 by construction. The
   expansion's library set must be chosen against this or the ceiling analysis is
   unidentifiable at 16 libraries exactly as it is at 4.
3. **GFP is 42% connected** — over half its variants have no measured Hamming-1 neighbour,
   so its ruggedness and navigability rest on a minority of the library.
4. **Manuscript-coupled analysis stages carried unchanged.** `05_make_docx`,
   `06_check_submission`, `12_inject_numbers` and `15_si_table_fragments` write into a
   `manuscript/` tree that is not part of this repository. They are migrated for provenance
   and will fail until either the manuscript is added or they are retargeted.
5. **Lint baseline: 37 pyflakes findings** across `src/` — unused imports, unused locals,
   f-strings without placeholders. None is behavioural. Left as-is because this pass is
   forbidden from changing behaviour, and removing an import is a behaviour change if the
   import has a side effect (several here register encoders on import).

## 5. Cleanup pass (Task 2)

`tools/clean_and_header.py`, applied to 77 files.

- **1,437 comments processed. 624 lifted into docstrings, the rest removed.** A comment is
  lifted when it names a statistical or methodological concept, or is long enough to be
  prose rather than a label; tool directives (`noqa`, `type:`, `pragma`) are left in place.
  The classifier errs towards lifting — a lifted triviality is noise, a dropped rationale is
  unrecoverable.
- **Every file carries the four-line header** (what it does / input→output / Author: Raj /
  License: MIT), placed after any shebang so files stay executable.
- **No behaviour changed, and this is verified rather than asserted.** The tool compares the
  AST before and after with all docstrings *removed*, and refuses to write any file whose
  AST differs. Three real defects in the tool were caught by that check during development
  (notes injected after a docstring's closing quotes; a presence-sensitive comparison that
  rejected every added docstring; `\N` in lifted LaTeX text read as a unicode escape).

## 6. Archived, not migrated

`archive/legacy_scripts/` holds 19 one-off scripts from the predecessor's `analysis/` —
mini-experiments, JCIM-era statistics, zero-shot baselines, aggregation helpers. They are
**not** cleaned or re-headered, and are kept only so results traceable to them remain
traceable. Nothing in `src/` imports them.

## 7. Renaming

Every reference to the legacy names `MAP` and `fastbench` is replaced: package paths,
imports, CSV names (`fastbench_master.csv` → `mldex_master.csv`), cache and structure
directories, the environment name, and the corpus name (`MLDEBench145k` → `MLDEx-145k`).
Zero residual references in `src/`.

---

## 8. `MLDEx` locked (2026-08-10)

**Naming, confirmed.** `MLDEx` is the project; `MLDEx` is the library set only.

**Data pinned.** ProteinGym 1.3 from Zenodo `10.5281/zenodo.15293562` — the canonical
`marks.hms.harvard.edu` host was unreachable. All three MD5s verified against the record:
archive `ca1a4d46941ef33cc972245347118c7d`, catalogue `c434631737013fceb56efc98056151e0`,
AF2 structures `442881616899de02cd1c1b0a57badd37`. 217 assay tables, 197 structures;
**16/16 libraries have both a table and a structure.**

**The decorrelation worked.** Epistasis versus library size moves from **+0.80 on the
four-library pilot to −0.10 on the 16**. The collinearity that made the ceiling analysis
unidentifiable is broken, and the credit goes to the libraries that are *small and
combinatorial* — ParD/ParE, GCN4, the two stability domains — which the pilot had none of.
Achieved **worst pairwise |ρ| = 0.567** (epistasis vs local optima) over the model covariate
set. Recorded in `config/libraries.yaml` before launch, as the pre-registration requires.

**Three covariates dropped from the model, each for a stated reason.** `budget_fraction_pct`
is definitional — it *is* a function of size, ρ = −1.00, so including it makes worst-|ρ|
trivially 1.0. `density_per_1e5` is constant by construction under the new primary endpoint.
`navigability` is ρ = −0.89 with local optima — the same construct measured twice. All three
remain in the reported covariate table as descriptives.

**Epistasis coverage floor added (25%).** A count floor alone was not enough: PARD3b clears
30 usable multi-mutants at 1.9% coverage, and a residual measured on 1.9% of a library's
combinations describes which combinations were assayed as much as the landscape. Epistasis
is therefore measured on **9** libraries, not 11 — GCN4 (0.3% coverage) and PARD3b fall
below the floor and return null, for the same reason a substitution library does.

**Flagged, and it changes a test.** Under the ratified primary endpoint (top 0.1 percentile)
the target count is 0.1% of the library *by construction*, so density is constant across all
16 and **H2 would be vacuous**. H2 is therefore evaluated at the secondary
fraction-of-maximum endpoint, where density genuinely varies. Recorded in
`preregistration.md` §1 rather than discovered during analysis.

**Errors in the work order, corrected not absorbed.** GB1 is 4-site, not 3-site (76 singles
= 4 × 19). The PhoQ landscape is Podgornaia & Laub 2015, not Poelwijk. Six of the seven
requested Tier-2 libraries and PhoQ are absent from ProteinGym 1.3 entirely; the stated
fallback chain terminates (PhoQ → second TrpB → also absent). ParD/ParE was substituted and
flagged. Deferred by decision: the six absent landscapes are not pursued.

## 9. Completion pass (2026-08-11)

**Connectivity floor for the graph metrics (50%).** Ruggedness and navigability are graph
statistics, and a graph built from a thinly sampled library is mostly isolated vertices.
GCN4 is 7% connected and was reporting 21,081 local optima per 10⁵; PARD3b 37% and 29,106.
Those describe what ProteinGym assayed, not the landscape. Both, and GFP at 42%, now return
null with the reason attached — the same treatment the epistasis coverage floor applies, for
the same reason. The achieved worst |ρ| is unchanged at 0.567, so the three were not driving
it; the floor removes a distortion rather than a result.

**`config/representations.yaml` and `config/regressors.yaml` added.** `factors.yaml`
referenced both and neither existed. They now carry the 28 representation levels by family
(with `needs_structure`) and the 9 regressors with their per-search-space tuning allocation,
and a test asserts they match `style.EMBEDDINGS` / `style.MODELS` exactly so config and code
cannot drift.

**Top-level `Makefile`.** `make test` / `landscape` / `analysis`. The default chain no longer
runs the manuscript-coupled stages, which is why `make all` previously could not succeed in
this repository at all.

**11 smoke tests**, up from 9: config-vs-code drift, and the connectivity floor.

## 10. Tuning protocol executed; campaign re-estimated (2026-08-11)

**The pre-registration was not implemented.** §3.3 and `config/regressors.yaml` fixed the
allocation at ≥10 Optuna trials per tuned hyperparameter; the code still passed a flat
`n_trials=20` and nothing read the config. A launch would have reproduced the exact
inequality the document says it removes — the one that inflates the between-regressor spread.
Now executed: `hpo.trials_for()` = max(20, 10 × d), default `hpo_mode="per_search_space"`,
legacy flat-20 reachable as `hpo_mode="flat"` for reproducing the published corpus.

The hyperparameter count is **derived** by running each search space against a counting stub,
not read from a table — a hand-maintained count is a second source of truth that drifts the
moment a space gains a parameter. `config/regressors.yaml` documents the numbers and a test
asserts the two agree.

**Cost of equalising, measured not assumed.** HPO-only multipliers measured on a real library
match the trial ratio (svr 1.51 vs 1.5, rf 1.98 vs 2.0, lightgbm 2.60 vs 2.5), confirming the
tuning portion scales linearly in trials. The run-level multiplier depends additionally on
HPO's share of a run, which is being measured per regressor.

**Campaign estimate**, `tools/estimate_campaign.py`, projected from per-(library, regressor)
timings in the published corpus with a per-regressor log-log size scaling, rather than from a
global mean — the failure mode that made every earlier estimate on this project too low.

| | CPU-hours | 512 cores |
|---|---|---|
| flat-20 tuning (published protocol) | 115,702 | 9.4 days |
| **equalised, measured** | **203,827** | **16.6 days** |

Multipliers measured per regressor on an idle machine, minimum of repeated timings
(`tools/measure_tuning_cost.py`): lightgbm 3.47×, xgboost 2.12×, rf 1.75×, svr 1.28×, and
1.00× for every regressor whose trial count is unchanged.

**lightgbm exceeds its own analytic ceiling and the reason is real.** If only the tuning
portion scaled, 50 trials against 20 would cap the multiplier at 2.5×; it measures 3.47×.
A larger trial budget selects a *bigger* model — n_estimators × num_leaves goes from 1,700 at
20 trials to 6,000 at 50 — and that cost is then paid on every remaining cycle, not just
during tuning. The same test on rf shows the opposite (40 trials picks 100 trees at depth 5
where 20 picks 150 at depth 11), so the effect is model-dependent and cannot be assumed
either way. This is why the multipliers are measured per regressor rather than derived.

The three boosted/bagged tree regressors carry **73%** of the campaign: xgboost 62,391
CPU-hours, lightgbm 45,275, rf 41,350. Equalisation is not evenly distributed.

*An earlier version of this section reported an upper bound of 226,998 CPU-hours from a
contended measurement that also produced impossible figures (lightgbm 98.96×, xgboost 0.27×).
That measurement is discarded in full; see §11.*

## 11. Discarded measurement (2026-08-11)

The first attempt at the tuning-cost multiplier ran two timing scripts concurrently on one
workstation. The results were not merely noisy: xgboost came out at 0.27×, meaning a
three-times-larger trial budget finished faster, and lightgbm at 98.96×. Both are impossible
and the whole run is discarded.

Two process disciplines are now enforced in `tools/measure_tuning_cost.py` and documented in
its docstring: time one thing at a time, and take the **minimum** of repeats rather than the
mean, because wall-clock has a hard floor and a long contaminated tail.

A hypothesis offered for the anomalous rf figure — that a bigger trial budget selects a
costlier model — was tested and **rejected for rf**, then found **true for lightgbm**. The rf
anomaly was contention; the lightgbm one is real. Both are recorded because the difference
between them is the reason the multipliers are measured per regressor.

## 12. Scheduling: where the cores actually go idle (2026-08-12)

Simulated the full grid under three orderings with predicted per-task costs
(`tools/simulate_schedule.py`). **The main campaign is not the problem.** 580,608 tasks over
even 4,096 cores is 142 tasks per core, and utilisation is 98.6-100% under any ordering; the
tail is amortised away. Hash sharding is also fine -- it balances cost to within 5%.

**The arms are the problem.** At 512 cores, in grid order:

| tasks | tasks/core | grid order | longest-first |
|---|---|---|---|
| 1,296 | 2.5 | 37% | 37% |
| 5,000 | 9.8 | 83% | **99%** |
| 20,000 | 39 | 95% | **100%** |
| 580,608 | 1,134 | 99.6% | 100% |

Longest-processing-time-first ordering is now the default (`MLDEX_ORDER=grid` disables it),
using a cost model fitted per regressor on the published corpus. Only the ORDER matters, so a
coarse model suffices -- a prediction uniformly wrong by a factor still sorts correctly.

**Below about ten tasks per core no ordering helps**, because 512 cores cannot be filled by
2.5 tasks each when costs span 4,341×. That is a sizing rule, not a scheduling one: ask for
cores such that tasks/core is at least ~40, or merge arms into one job.

`MLDEX_SHARD_BY=matrix` added. The default run-id hash gives every shard every one of the 448
(library, representation) matrices, which is wasteful across nodes; sharding on the matrix
group instead puts a few matrices on each node, so longest-first ordering inside a node does
not thrash the page cache. That is the combination that gets both locality and a full node.

## 13. HPC review against the real cluster (2026-08-12)

Inspected the live Barnard workspace rather than reasoning from the scripts. `seff` on the
completed jobs is the ground truth and it is not good:

| | measured |
|---|---|
| CPU efficiency | **20–42%**, mean ~31% |
| Memory efficiency | 79–**103%** of 240 GB |
| Cores per job | 96 logical (from `--cpus-per-task=48`) |
| Campaign jobs run | 589 `fb_campaign` + 39 esmc + 24 slae |

**The campaign was memory-bound, not CPU-bound, and the cause is one line.**
`mlde.run_mlde` filters the library with `X = X[keep]`. Fancy-indexing a memmap materialises
a **private in-RAM copy per worker**, so the shared page cache is lost the moment the ΔΔG
filter removes even one row — and on PHOT it removes 139 of 167,511. For PHOT × ESM2 that is
857 MB per worker; at 94 workers with `MATRIX_CACHE_MAX=3` it is ~242 GB, which is exactly
the 240 GB limit, exactly the 98–103% memory efficiency measured, and exactly why 27 of 40
shards were OOM-killed at `n_jobs=104`. Workers then had to be held below cores, which is
what the 31% CPU efficiency is.

**The expansion does not inherit this.** Pre-registration §3.2 applies no prefilter, so
`len(keep) == len(ddg)`, the copy is skipped and the memmap stays shared: ~857 MB once per
node instead of per worker, a ~94× reduction. Memory stops being the constraint and workers
can equal cores.

Two further fixes now in `run.sbatch`, neither of which the old campaign had:

- `MLDEX_BATCH_SIZE=1`. The old scripts never set it, so every HPC job ran on joblib's
  default batch of 8 — the same dispatch starvation measured locally at 19% of core-hours.
  This is consistent with the straggler tail that was worked around by tripling
  `cpus-per-task` from 16 to 48 rather than fixed.
- `MLDEX_ORDER=lpt` and `MLDEX_SHARD_BY=matrix`, so each allocation holds few matrices and
  orders its own work longest-first.

All six `.sbatch` files are migrated (they were missed in the original pass, which globbed
only `*.py` and `*.sh`, leaving `submit_campaign.sh` pointing at a file that did not exist).
`run.sbatch` is retargeted to 24 cores / 120 GB with every prior lesson kept and annotated:
the `p_proteome` account switch, `nproc`-derived worker count for hyperthreading, one BLAS
thread per worker, bounded matrix cache, 1-day backfill-eligible legs, USR1 grace trap,
requeue, and the heartbeat/STATUS reporter.

---

## Auxiliary encoders (ESM-C, SLAE) — six defects, all silent

Found while filling the 64 caches the main encode array cannot produce, because ESM-C and
SLAE each need their own environment. None of these announced itself: five would have
produced a *completed* job that encoded nothing or encoded the wrong thing.

**1. The ESM-C layer sweep's output was read by nobody.** `esmc_layer_sweep.py` writes
`config/esmc_layers.json`; the encode path resolved its layer from the hard-coded
`extras.ESMC_LAYERS`, which covers only the four published-corpus libraries. The other
twelve resolved to `None` — the **final** layer — while those four used a tuned one. That is
a mixed read-out inside a single factor level, and it is invisible in every output.
Measured on YAP1: layer 17 gives held-out ρ = +0.510, the final layer 35 gives +0.391. Fixed
by `extras._swept_layers()`, precedence `MLDEX_ESMC_LAYER` > swept > published > final.

**2. `encode_esmc.sbatch` encoded the legacy four-library study.** `LIBS=(YAP1 RASK GFP
PHOT)`, `--array=0-3`. Same class as the `--grid` defect already recorded above. Now 16
libraries, `--array=0-15`.

**3. `PYTHONPATH` omitted `/src` in both `encode_esmc.sbatch` and `encode_slae.sbatch`.**
`mldex` is under `src/`, so every task would have died with `ModuleNotFoundError` before
reaching a GPU. Both now gate on `import mldex` and exit 3.

**4. Every SLAE asset path was wrong.** `$SLURM_SUBMIT_DIR/mldex/tools/...` resolves to
`<repo>/mldex/mldex/tools/...` — a doubled segment that does not exist — and the PDB/MSA
directories were given as nested `data/structures/pdb` and `data/structures/msa` when the
layout on disk is flat (`data/structures/*.pdb`, `data/msa/*`). Its grid pointed at
`campaign_slae.json`, a legacy four-library file absent from this repo; replaced by
`config/campaign_slae16.json` (16 × 3 = 48 pairs).

**5. The SLAE environment variables were exported under names the code does not read.** The
encoder reads `MLDEX_SLAE_{CKPT,BATCH,NJOBS,CROP_A,CHUNK}` and only those; the script
exported the `MLDEX_SLAE_*` spellings. The checkpoint went unfound — but the more dangerous
half is that a run which *did* find it would have silently discarded `CROP_A=0` (cropping is
broken) and `BATCH=8` (the guard against the e3nn tensor-product OOM). All are now mirrored.

**6. A shard that skipped all its pairs reported DONE.** `--encode-only` exits 0 whether it
encodes or skips, so all 16 SLAE shards logged `DONE` having produced zero caches. The
status file said the same. `encode_slae.sbatch` now counts caches before and after and exits
4 when a shard produces none.

Two further defects in `esmc_layer_sweep.py` itself, both caught by canary runs rather than
by review: it read a column `y` that `load_dataset` does not return (the target is
`Norm_Score_1`), and it passed `_esm_c_residues`' **generator** of variable-length `(L_i, d)`
arrays straight to `np.asarray`, which cannot stack them. Residues are now mean-pooled per
sequence before stacking.

The sweep array also writes per-library sidecars (`config/esmc_layers.d/<LIB>.json`) merged
by `hpc/esmc_layer_merge.py`: sixteen array tasks each rewriting one shared JSON is a
lost-update race in which the last writer wins and most libraries vanish.

**Standing caveat, unchanged.** ESM-C enters the design with a tuned read-out while every
other language model enters with its conventional one. Pre-registration §3.4 excludes it
from the separability claim for exactly this reason. Fixing the plumbing makes the tuning
real and reproducible; it does not make the comparison symmetric.

---

## Sub-sharding regression: worker OOM reported as `ERROR code=1`

`MLDEX_SUBSHARD` (added mid-campaign to rebalance stragglers) splits a shard's scenarios by
**run id**. That interacts badly with `MLDEX_SHARD_BY=matrix`, which exists precisely so an
allocation walks **one matrix group at a time** -- the assumption that makes
`MLDEX_MATRIX_CACHE_MAX=3` safe. Sub-sharded jobs scatter their runs across every matrix the
parent owned, so workers hold several matrices concurrently; on the wide groups (GB1pairs /
HIS7 / AAV2 descriptors are ~19 GB each) that exhausts the 120 GB allocation.

23 sub-shards died this way on 2026-08-19, clustered exactly where predicted: **all eight**
sub-shards of shard 63, four of 68, four of 72, three of 1.

**The failure is invisible in the obvious place.** Slurm marks a job `OUT_OF_MEMORY` only
when the *batch step* is killed. Here a joblib *worker* is OOM-killed, python raises
`TerminatedWorkerError`, and `run.sbatch` exits 1 -- so `sacct` shows `FAILED`, and only the
log reveals `{SIGKILL(-9)}` plus `Detected 1 oom_kill event`. Counting `OUT_OF_MEMORY` states
undercounted OOM by 4x (6 reported, 29 actual).

Compounding it, `exit 1` is deliberately treated as a real error that does **not**
auto-continue -- correct, since chaining on a genuine bug would loop forever -- so these 23
shards stayed dead from 19 Aug rather than restarting. Their work stalled silently while the
`STATUS.*` files still read `RUNNING_HEALTHY` for shards that no longer existed.

Fix: relaunch sub-shards with `MLDEX_MATRIX_CACHE_MAX=1`. A cache of 3 is not merely useless
when runs are scattered across matrices -- it is the direct cause of the OOM.

**Lesson for the design:** `SHARD_BY=matrix` and sub-sharding by run id are contradictory
partitioning strategies. The memory safety of the matrix cache depends on locality that
sub-sharding destroys. If straggler rebalancing is wanted in future, split by *matrix group*
(giving each sub-shard a disjoint subset of the parent's matrices) rather than by run id.

---

## Pre-registered deviation: `gaussian_process` dropped from the remaining campaign (2026-08-24)

**Decision:** no further `gaussian_process` scenarios are run. 41,075 of 64,512 GP scenarios
(63.7%) are already complete and stand as data; the remaining 23,437 (36.3%) are permanently
absent, by decision, not by attrition. Every other regressor's design is unaffected.

**Reason, stated in advance of looking at what GP's absence would do to any result:**
`GaussianProcessRegressor` refits by Cholesky decomposition on the training set, O(n^3), every
cycle, and again on every HPO trial (`hpo_every=5`, >=10 trials/hyperparameter -- both fixed
by `preregistration.md` §3.3 before launch). Cost grows with the cube of a training set that
itself grows every cycle. This is a property of the estimator, known in advance, not a
consequence of GP's observed success rate -- the published 145k-run corpus already measured
GP at 27.7% of total compute for a 0.406 mean success rate, tied for the worst of nine
regressors, and that number was known before this decision, not discovered by it.

**Direct evidence it is now disproportionate to the remaining budget.** A real pilot on 180
AAV2 scenarios (Leipzig `paul` partition, 38 workers, LPT-ordered so the most expensive
scenarios are drawn first) put 38 of 38 concurrently-running scenarios into the front of the
queue as `gaussian_process`. All 38 exceeded a 2-hour single-core wall-clock limit; the job
timed out having completed **zero** of 180 scenarios, having spent 58.7 real CPU-hours. No
other regressor produced this failure mode in any prior run of the campaign.

**Coverage is not uniform -- it clusters by library, tracking pool size and LPT's cost
estimate, not anything about the library's science:**

```
GFP   100.0%   YAP1   98.4%   RASK   96.3%   PHOT   80.9%
GCN4   73.6%   PARD3  73.4%   PARD3b 69.0%   GB1    62.1%
GRB2   59.0%   STAB1  58.7%   STAB2  56.9%   PABP   46.6%
GB1pairs 45.6% BLAT   40.6%   HIS7   30.4%   AAV2   27.5%
```

Zero `(library, n_start, n_gain, seed)` cells have zero completed GP runs -- every cell keeps
*some* GP support, so no downstream estimate is undefined, only unevenly precise.

**Worst-case bound on what the missing 36.3% could do**, Table S37's method applied to GP's
own per-library success proportion (`m/(n+m)`, distribution-free, no assumption about what
the absent runs would have shown): GFP/YAP1/RASK/PHOT stay under 20 percentage points; the
five worst -- STAB2 (43.1), GB1pairs (54.4), BLAT (59.4), HIS7 (69.6), **AAV2 (72.5)** -- are
not footnote-sized the way the original Table S37's four cells were. Full per-library table
and the marginals it threatens (I², the regressor-vs-representation contrast, per-library
GEE fits) are in `GP_COVERAGE_ANALYSIS.md`.

**A specific limitation this creates, not previously anticipated:** the published paper's
calibrated-vs-bootstrap-uncertainty account (`body.tex`, "Acquisition Policy and Target
Sparsity", `\label{sec:acq}`) uses GP as the reference point for a well-calibrated predictive
variance, against which the other eight regressors' bootstrap-ensemble variance is shown to
be under-dispersed, and ties that calibration gap to the greedy-vs-EI deficit at
$\rho=$`\NcalRho`. Any extension of that comparison to the 16-library corpus now measures
GP's calibration almost entirely from the cheap, well-covered libraries (GFP/YAP1/RASK/PHOT-
like) and barely at all from AAV2/HIS7/GB1pairs/BLAT. State this as a limitation on that
specific comparison if/when it is extended to MLDEx -- do not present it as
full-corpus GP calibration.

See `preregistration.md` §5 for the formal deviation entry and `GP_COVERAGE_ANALYSIS.md` for
the complete coverage table, per-library bounds, and reasoning.

---

## Discovered during Leipzig handoff prep: the transferred `envs/mldex` is a broken symlink

`rsync -a` preserves symlinks rather than following them. `mldex/envs/mldex` on TU Dresden was
itself a symlink (see the earlier entry: the weak `envs/mldex` was renamed to
`mldex_incomplete_DO_NOT_USE` and `envs/mldex` re-pointed at a separately-verified env located
at the workspace-root path `envs/fastbench`, not at `mldex/envs/`). The relay transfer copied
that symlink verbatim. On Leipzig it now reads:

```
envs/mldex -> /data/horse/ws/rasi995g-ALEX_PROJECT/envs/fastbench
```

a TU-Dresden-only path. **The actual campaign environment never transferred; the symlink did,
and it is broken on Leipzig.** This is why the transfer's own checksummed verification step
(finalize_and_clean.sh) correctly refused to delete the local staging copy -- it caught the
mismatch and left everything in place rather than deleting on a false success.

**What was actually used for the AAV2 pilot instead:** a fresh conda env (`envs/pilot`), built
natively on Leipzig from `environment.yml`'s package list rather than transferred. Comparison
against the pinned versions:

| package | pinned (`environment.yml`) | `envs/pilot` (Leipzig, fresh build) | match? |
|---|---|---|---|
| numpy | 2.4.6 | 2.4.6 | yes |
| scipy | 1.17.1 | 1.17.1 | yes |
| scikit-learn | 1.9.0 | 1.9.0 | yes |
| pandas | 3.0.3 | 3.0.5 | no |
| xgboost | 3.0.2 | 3.2.0 | no |
| lightgbm | 4.6.0 | 4.7.0 | no |
| optuna | 4.9.0 | 4.1.0 | no -- older, not newer |

The three most consequential packages for model behaviour (numpy/scipy/sklearn) match
exactly. `optuna` is the largest drift (4.1 vs 4.9, several minor releases apart) and is the
one most likely to matter, since it drives HPO trial sampling. **Not yet resolved: whether to
pin a proper `envs/mldex` on Leipzig from the exact `environment.yml` spec before resuming any
campaign work, or to accept and document the `envs/pilot` drift.** Do not resume real campaign
runs on Leipzig against `envs/pilot` without deciding this first -- it was built for a
diagnostic pilot, not for producing comparable results.

---

## Resolved: `envs/mldex` on Leipzig rebuilt properly, symlink swapped (2026-08-25)

Fixes the broken-symlink gap recorded above. Built fresh, natively on Leipzig, from
`environment.yml` directly (not transferred, not the "pilot" substitute) --
`/work2/py61jagu-MLDEX/environment_leipzig.yml`, one deviation from the exact spec:

- **`statsmodels`**: pin removed. `statsmodels==0.14.2`'s conda-forge build available on
  Leipzig requires `scipy<1.16`, incompatible with pinned `scipy=1.17.1`. Analysis-time
  dependency only (GEE fits) -- not imported by the sweep. Resolved to `0.14.6`.

Every sweep-critical package matches the pin exactly: numpy 2.4.6, scipy 1.17.1,
scikit-learn 1.9.0, xgboost 3.0.2, lightgbm 4.6.0, pandas 3.0.3, optuna 4.9.0. `mldex` itself
imports cleanly through it.

Two things found and fixed along the way, worth recording so they aren't re-debugged blind:

1. **`optuna` appeared to be 4.1.0, not the pinned 4.9.0**, when checked without
   `PYTHONNOUSERSITE=1`. `conda list` confirmed 4.9.0 was genuinely installed -- the
   mismatch was a stray `optuna-4.1.0` sitting in `~/.local/lib/python3.11/site-packages`
   on the Leipzig account, shadowing the conda env at import time. `PYTHONNOUSERSITE=1`
   (already standard in every `.sbatch` script in this repo) resolves it. Not a real
   environment defect -- an artifact of testing without the production invocation's own
   env vars.
2. **`torch` does not import** -- `libnvJitLink.so.12: cannot open shared object file`, a
   transitively-missing CUDA 12.1 runtime lib for the `torch==2.5.1+cu121` wheel. **Left
   unfixed, deliberately**: `paul` has no GPU, and the sweep code path never imports torch
   (encoding is already complete; the sweep only reads cached `.npy` matrices). Chasing full
   CUDA compatibility on a GPU-less partition for a package nothing here calls would be
   effort spent on a dependency that doesn't matter. If this env is ever reused on a GPU
   partition (`paula`/`clara`) for re-encoding, fix this first -- do not assume it works.

`envs/mldex` on Leipzig is now the real directory (swapped from the broken symlink), verified
end-to-end: `import mldex, sklearn, xgboost, lightgbm, pandas, optuna` succeeds through it
with `PYTHONNOUSERSITE=1 PYTHONPATH=.../src`.

---

## 2026-10-08 -- Confirmatory-analysis deviations and campaign close-out

Logged before the confirmatory numbers are quoted anywhere. Each entry: what changed, why, and
what it does to the pre-registered claim. Code: `tools/mldex_reduce.py`,
`tools/mldex_final_tables.py`, `tools/mldex_extra_tables.py`,
`tools/mldex_config_guide.py`, `tools/mldex_final_figures.py`; outputs in
`results/derived/final/`.

### D1. Runs whose starting set already holds a primary-endpoint target are excluded

The pre-registered seeding (section 3.2) draws uniformly from the library minus variants at or
above 0.95 of the maximum. It does **not** exclude variants at or above the *primary* threshold
(the top 0.1 percentile), which for 13 of 16 libraries lies below 0.95 of the maximum. A draw of
n_start variants therefore contains a primary target with probability 1 - 0.999^n_start: 9.5%
at n_start = 100, 63% at 1,000. Measured: 29% of non-GP runs (150,505 of 516,068) succeed before
any model is fitted. The draw is identical across every arm of a scenario, so excluding these runs
conditions on a pre-treatment variable and removes an attenuation rather than imposing a bias.
Analysis population: 365,563 eligible runs (243,708 on the guided arms).
Effect on the claims: none of the pre-registered tests changes direction; absolute success rates
are not comparable to a population that includes these runs (`T0_start_target_by_nstart.csv`,
Figure 1c, Figure S3).

### D2. Primary endpoint is read at a matched assay budget, not as the runs terminated

Section 3.1 fixes the top-0.1 percentile as primary but not the budget at which it is read. A
cycle-defined stopping rule lets batch size alone vary the number of assays spent, so the
as-terminated endpoint ranks batch sizes by budget. The endpoint used is "primary target reached
within A acquired assays", A = 100 and 400 (200 and 300 in the budget curves), NaN where an arm
cannot reach A inside the 40-cycle cap. A continuous endpoint, assays to the primary target capped
at 400 (RMST), is reported as a sensitivity analysis that does not saturate on easy libraries.
Runs that stop on the 0.95 target below the primary threshold (GFP, STAB2 only) are right-censored
and dropped from the denominator.

### D3. Heterogeneity fitted on two scales, CR2 via bias-reduced linearisation

H1 is fitted per library as a GEE with independence working correlation and CR2 standard errors
(Bell-McCaffrey, as in the four-library study), on the logit scale (pre-registered) and on the
identity link (risk difference; immune to quasi-complete separation at 98%-success libraries).
All eight specifications (2 budgets x 2 links x all arms / guided arms) are reported. One fit did
not converge sanely (PHOT, logit, 400 assays, guided arms: coefficients beyond |15|); it is flagged
in `T2_gee_fit_diagnostics.csv` and its identity-link counterpart is unaffected.

### D4. ESM-C excluded from every comparison of combinations

Applied as pre-registered (section 3.4) but now implemented everywhere: tie counts, "best
combination", the recommendation table, the language-model-versus-cheap contrasts and the
leave-one-library-out transfer exclude `esmc_600m`. It remains a level of the design in H1.

### D5. 14 runs ended in a numerical failure and are absent

`error:LinAlgError` on RASK x Georgiev x linear at n_start = 1,000, no trajectory. Same class as the
four failures in the four-library study. Complete-case; the bound m/(n+m) is 0.0025 percentage
points on any marginal.

### D6. gaussian_process excluded from all analyses

Already logged (section 5, 2026-08-24). 41,075 completed GP runs are not analysed; coverage ranges
from 27.5% (AAV2) to 100% (GFP). The non-GP corpus is 516,068 runs, of which 365,563 are eligible.

### D7. The last 92 runs were resumed with mid-run checkpointing

The final 92 runs (GB1pairs x cheap encodings x SVR) need 50-70 hours each (one SVR cycle costs
1-3 h on a 536,962-variant pool); no Leipzig partition allows more than 48 h. Two walltime
settings sized from *completed* runs (10 h and 48 h) killed 211 jobs and wasted ~28,000 CPU-hours
(survivor bias: the outstanding runs are the slowest by construction). Fix: `run_mlde` now saves
its full loop state after every cycle (training set, best score, plateau counter, trajectory,
hyperparameters, RNG state) when `MLDEX_CKPT_DIR` is set, and resumes from it. Verified before
deployment: a run interrupted twice and resumed across three jobs is **bit-identical** to an
uninterrupted run (trajectory, per-cycle metrics, outcome) for greedy and EI with ridge, RF, SVR
and XGBoost. No run in the corpus changed outcome as a result; resumed runs carry
`resumed_from_cycle` in their audit dict.

### D8. Finding recorded, not a deviation: the plateau rule confounds batch size beyond 100 assays

`n_cancel = 10` idle cycles is 100 assays of patience at batch 10 and 1,000 at batch 100. At 200
acquired assays 36% of batch-10 runs (40% at 300 and 400) have already stopped without the target,
against 0% for batches of 50 and 100 (`T5_early_stop.csv`, Figure 3c). Up to 100 acquired assays no
run can have stopped and batch 10 leads batch 100 by +8.1 percentage points on 16 of 16 libraries.
Beyond that, the batch-size contrast mixes the information benefit of frequent updates with
patience. Separating them needs new runs (patience defined in assays); see the open items in
`manuscript/RESULTS_FOR_WRITING.md`.

### Operational incident (2026-09-24): Leipzig workspace expired

`/work2/py61jagu-MLDEX` expired because it was never extended; every running job crashed at its
next write. Restored with `ws_restore`, results intact (completed-run count only ever increased).
Workspace now extended to 2026-11-05 (5 extensions left). Local verified backups:
`backups/leipzig_20260907`, `_20260925`, `_20260930`.
