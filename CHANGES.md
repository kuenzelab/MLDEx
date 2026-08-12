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

## 8. `MLDEprism-16` locked (2026-08-10)

**Naming, confirmed.** `MLDEx` is the project; `MLDEprism-16` is the library set only.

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
