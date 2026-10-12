# `gaussian_process` coverage after the deviation decision (2026-08-24)

> **Historical working note.** Kept for provenance, not maintained. It records what was
> happening at the time it was written, including plans that changed, paths that no longer
> exist and counts that were later corrected. For the current state read
> [the documentation index](../README.md); for what changed and why, read
> [the changelog](../changelog.md).
>
> MLDEx is **one project and one paper**. Earlier stages described here — a smaller thesis
> analysis and a four-landscape manuscript — are superseded stages of the same study, not
> separate work, and are not cited as prior work anywhere.

Author: Raj · Decision: drop remaining `gaussian_process` scenarios, run no further GP cells.
See `CHANGES.md` and `preregistration.md` §5 for the pointer entries this file backs.

## Why this decision was made

A real pilot on Leipzig's `paul` partition -- 180 real AAV2 scenarios, actual
`mldex.hpc.campaign` code against actual cached matrices, 38 concurrent workers, LPT-ordered
(most expensive scenarios dispatched first) -- put `gaussian_process` in 38 of the first 38
queue slots. All 38 exceeded a 2-hour single-core wall-clock budget; the job hit its time
limit having completed **zero of 180 scenarios**, having spent **58.7 real CPU-hours**.

Mechanism, not a bug: `GaussianProcessRegressor` refits by Cholesky decomposition on the
training set every cycle (O(n^3)) and again on every HPO trial (`hpo_every=5`, >=10
trials/hyperparameter, both fixed in advance by `preregistration.md` §3.3). The training set
grows every cycle, so cost compounds across up to 40 cycles. This was already known to be
expensive -- the published 145k-run corpus measured GP at 27.7% of total compute for a 0.406
mean success rate, tied for worst of nine regressors -- the pilot confirmed it is now
*disproportionate*, not merely *high*, for the libraries still most remaining.

**The decision rests on this known cost property, decided in advance of and independent of
GP's observed success rate in this expansion.** That distinction matters for how the
deviation reads in the manuscript: it is a compute-budget decision, not a result-driven one.

## Data source and method

- Completed-run set: `mldex_master.shard*.csv` (the same glob used for every official
  progress count during the campaign), deduplicated by `run_id`. 373,277 unique run_ids --
  matches the reported stop-time figure exactly.
- `mldex_master.PRESHARD_SALVAGE.csv` (384 rows, pre-sharding-fix salvage) checked
  separately: all 384 already present in the official set, contributes nothing new.
- Design side: the full 580,608-scenario grid from `build_grid()` against
  `config/campaign_mldex16.json`, filtered to `model == "gaussian_process"` -> 64,512
  scenarios (exactly 580,608 / 9, as expected).
- Bound method: Table S37's formula, unchanged -- *"A success proportion computed on n
  present runs with m absent can differ from the complete-data proportion by at most
  m/(n+m), whatever the absent outcomes were."* Distribution-free, no assumption about the
  missing mechanism needed. Applied here to GP's own per-library success proportion, which
  is the quantity every downstream marginal (I², the regressor-vs-representation contrast,
  per-library GEE fits) consumes as an input.

## Overall coverage

```
total GP scenarios : 64,512
completed          : 41,075   (63.7%)
missing (permanent): 23,437   (36.3%)
```

## Coverage by library

Clustered by library, not scattered -- tracks pool size / LPT's cost estimate, exactly as
expected once the pilot identified the mechanism.

| library | done | total | % done |
|---|---:|---:|---:|
| GFP | 4,032 | 4,032 | 100.0 |
| YAP1 | 3,967 | 4,032 | 98.4 |
| RASK | 3,884 | 4,032 | 96.3 |
| PHOT | 3,260 | 4,032 | 80.9 |
| GCN4 | 2,966 | 4,032 | 73.6 |
| PARD3 | 2,960 | 4,032 | 73.4 |
| PARD3b | 2,781 | 4,032 | 69.0 |
| GB1 | 2,502 | 4,032 | 62.1 |
| GRB2 | 2,379 | 4,032 | 59.0 |
| STAB1 | 2,365 | 4,032 | 58.7 |
| STAB2 | 2,295 | 4,032 | 56.9 |
| PABP | 1,877 | 4,032 | 46.6 |
| GB1pairs | 1,837 | 4,032 | 45.6 |
| BLAT | 1,638 | 4,032 | 40.6 |
| HIS7 | 1,225 | 4,032 | 30.4 |
| AAV2 | 1,107 | 4,032 | 27.5 |

## Coverage by (library, n_start, n_gain, seed) cell

- 768 total cells (16 libraries x 4 n_start x 4 n_gain x 3 seeds), 84 GP scenarios per cell
  (28 representations x 3 acquisitions).
- **Cells with zero completed GP scenarios: 0.** Every cell retains some GP support, so no
  downstream point estimate is undefined -- only unevenly precise.
- Per-cell completion %: min 16.7, median 61.9, mean 63.7, max 100.0, stdev 22.3. The spread
  is real and tracks the library-level pattern above; it is not an artefact of n_start/n_gain
  variation within a library.

## Worst-case bound, per library

`bound = 100 * m / (n + m)`, where n = completed GP runs for that library, m = missing GP
runs for that library (permanently absent, post-decision).

| library | n (done) | m (missing) | bound (pp) |
|---|---:|---:|---:|
| GFP | 4,032 | 0 | 0.00 |
| YAP1 | 3,967 | 65 | 1.61 |
| RASK | 3,884 | 148 | 3.67 |
| PHOT | 3,260 | 772 | 19.15 |
| GCN4 | 2,966 | 1,066 | 26.44 |
| PARD3 | 2,960 | 1,072 | 26.59 |
| PARD3b | 2,781 | 1,251 | 31.03 |
| GB1 | 2,502 | 1,530 | 37.95 |
| GRB2 | 2,379 | 1,653 | 41.00 |
| STAB1 | 2,365 | 1,667 | 41.34 |
| STAB2 | 2,295 | 1,737 | 43.08 |
| PABP | 1,877 | 2,155 | 53.45 |
| GB1pairs | 1,837 | 2,195 | 54.44 |
| BLAT | 1,638 | 2,394 | 59.38 |
| HIS7 | 1,225 | 2,807 | 69.62 |
| **AAV2** | 1,107 | 2,925 | **72.54** |

**Pooled across all 16 libraries:** n=41,075, m=23,437 -> bound = **36.33 pp**.

### Read this honestly, not softened

The original Table S37 (four absent cells, published corpus) reported bounds small enough to
be a footnote. This is not that. For AAV2 and HIS7, the worst-case displacement on GP's own
per-library success rate is **~70-73 percentage points** -- on a 0-100% scale, close to *no
information*: the true complete-data value could sit almost anywhere within that range.
GB1pairs, BLAT, PABP, STAB1/STAB2, GRB2 all sit in the 41-59 pp range -- also large, not
dismissible. GFP, YAP1, RASK, PHOT remain solid (<=19 pp).

## What this threatens, specifically

- **Per-library GEE fits.** GP's coefficient for AAV2/HIS7/GB1pairs/BLAT/PABP/STAB1/STAB2/GRB2
  is essentially unconstrained by this bound in the worst case. GFP/YAP1/RASK/PHOT are fine.
- **I² (H1's primary statistic).** This bounds the *inputs* (per-library point estimates) to
  the cross-library homogeneity test for the affected libraries. Propagating a ~70 pp input
  uncertainty through the CR2/Q-statistic machinery has not been done here -- that is a real
  computation, not a swap-bound, and is not fabricated in this note. An input with a bound
  this large is not a minor perturbation and should be treated as a live question when H1 is
  finally run, not assumed away.
- **The regressor-vs-representation contrast** (`preregistration.md` §3.3: unequal tuning is
  "the direction that manufactures the regressor-versus-representation contrast rather than
  obscuring it"). GP is 1 of 9 regressor levels, so it has outsized leverage on the
  regressor-side dispersion estimate specifically. Representation-level estimates are
  comparatively insulated: each pools across all 9 regressors, so GP's absence dilutes
  roughly 1/9 of their input rather than dominating it. The regressor-side estimate is the
  one at risk.
- **The calibrated-vs-bootstrap-uncertainty thread** (`body.tex`, "Acquisition Policy and
  Target Sparsity", `\label{sec:acq}` -- the published 4-library paper, not yet extended to
  this corpus). That section uses GP as the reference point for a well-calibrated predictive
  variance, contrasted against the other eight regressors' under-dispersed bootstrap-ensemble
  variance, and ties the calibration gap to the greedy-vs-EI success deficit. Any extension
  of that specific comparison to the 16-library corpus now measures GP's calibration almost
  entirely from the cheap, well-covered libraries (GFP/YAP1/RASK/PHOT-like) and barely at all
  from AAV2/HIS7/GB1pairs/BLAT. State this as a limitation on that comparison specifically if
  and when it is extended here -- do not present it as full-corpus GP calibration.

## Raw data

`gp_coverage.json` on the Leipzig workspace (`/work2/py61jagu-MLDEX/gp_coverage.json`) has
the complete per-cell breakdown (all 768 cells, done/total) behind the by-library summary
above, generated by `tools/bandwidth_bench/../gp_coverage.py` (job 27329709, Leipzig `paul`
partition, 2026-08-24).
