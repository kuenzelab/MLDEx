# MLDEx

A factorial benchmark of **machine-learning-guided directed evolution (MLDE) configuration
decisions**, run as multi-round campaigns across deep mutational scanning libraries.

Four decisions are crossed in one balanced design — how a variant is **represented**, which
**regressor** is fitted, how the next **assay batch** is selected, and how **large** that
batch is — so that the return on an experimental decision is measured against the return on
a modelling one within a single study. The unit of analysis is a *campaign*, not a
prediction, which is what distinguishes this from ProteinGym and FLIP.

---

## Scope: what is established, and what is being attempted

**Floor — established on four libraries (`MLDEx-145k`, 145,148 campaigns).**

- Which configuration decision dominates is a property of the **library**, not of MLDE.
- **Target density does not explain it.** Under a random null arm, difficulty tracks density
  exactly; under the guided policies it does not — YAP1 holds 2 post-filter targets to GFP's
  78 and is the easier library.
- The **batch-size effect reverses with the assay budget**: the smallest batch leads by
  4.1 pp at 100 acquired assays and trails by 10.0 pp at 400, crossing on every library.
- **The leading representation–regressor combinations are not separable** at this design's
  resolution of 14.2 pp, across a 180-fold spread in compute. Differences below that bound
  are not ruled out.

**Ceiling — attempted, not established.** That some property of the landscape, *measurable
before a campaign*, predicts which decision to prioritise.

This is labelled exploratory and will be reported that way whatever it returns. In the
four-library corpus every candidate covariate is collinear — epistasis with library size at
Spearman +0.80, epistasis with navigability at +1.00 — so the model is unidentifiable there,
and sixteen libraries do not fix it unless they are chosen *against* the collinearity. The
design therefore reports its **achieved worst pairwise |ρ|** as a quantity, rather than
claiming a model it cannot support. See `preregistration.md` §1.

---

## Layout

```
mldex/
├── config/              factor levels, library set, endpoint, seeding rule
├── src/mldex/
│   ├── simulation/      campaign engine — seeded, stable-sorted
│   ├── landscape/       landscape covariates + the decorrelating library selector
│   ├── analysis/        the regenerate-every-number pipeline
│   └── hpc/             cluster campaign runner
├── data/                POINTER ONLY — see data/README.md; nothing here is tracked
├── tables/  figures/    generated outputs
├── tests/               smoke tests that run without a cluster
└── archive/             one-off scripts kept for traceability, not maintained
```

## Install

```bash
conda env create -f environment.yml     # one locked environment for the whole expansion
conda activate mldex
pip install -e .
pytest                                  # must pass before any cluster launch
```

## Reproducing the analysis

```bash
make -C src/mldex/analysis all
```

regenerates every table, figure and reported number from the archived run log. Fetch the log
first — see `data/README.md`.

## Reproducibility — read this before comparing to the published corpus

**The simulation in this repository is seeded and reproducible. The published corpus was
not.**

`MLDEx-145k` set no global random seed, and its starting-set draw used a non-stable sort over
a ΔΔG column that is a placeholder zero for most variants — so which variants seeded a
campaign depended on the numpy build. Re-running the released selection on a different build
reproduced 2 of 54 (library, n_start, seed) cells. For that corpus the **archived log, not
the code, is the primary artefact**, and each run records the identity of its starting set so
a run can be reproduced by identity rather than by seed.

In this repository a run is a function of `(config, seed)`: `global_seed` in
`config/factors.yaml`, a stable sort in the seed pool, and a smoke test that asserts both.
The legacy behaviour remains reachable as `start="ddg_unstable"` **only** for reproducing the
published corpus.

Cost of the change, measured on YAP1 over 1,152 paired runs: overall success −2.1 pp
(95% CI −6.6 to +2.3), greedy −8.3 pp (−14.2 to −2.4). Details in `CHANGES.md`.

## Data

Nothing large is tracked in git. The run log and the DMS tables live on Zenodo and
ProteinGym respectively; `data/README.md` is the pointer and `data/` is gitignored.

## Provenance

The simulation and analysis code originated in a predecessor repository under the internal
name `MAP`. This is a fresh history; `CHANGES.md` records why, what was migrated
byte-identically, what was archived, and every bug found on the way — including two in the
new landscape module that were fixed before shipping and five flagged rather than fixed.

## Licence

MIT, © 2026 Raj. The released run log is CC0 — a software licence is not the right
instrument for a dataset.
