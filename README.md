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

**Ceiling — an exploratory pilot, not a gate.** That some property of the landscape,
*measurable before a campaign*, predicts which decision to prioritise. Reported as
exploratory whatever it returns; no claim in the abstract rests on it.

In the four-library corpus every candidate covariate was collinear — epistasis with library
size at Spearman **+0.80**, epistasis with navigability at +1.00 — so the model was
unidentifiable, and sixteen libraries would not fix that unless chosen *against* the
collinearity. The expansion set `MLDEprism-16` was chosen that way, and it worked:
**epistasis vs size is now −0.10**, with an achieved **worst pairwise |ρ| of 0.567**
(epistasis vs local optima). The libraries that break it are the ones that are *small and
combinatorial* — ParD/ParE, GCN4, the stability domains — which the pilot had none of.
See `docs/library_verification.md` and `preregistration.md` §1.

---

## Layout

```
mldex/
├── config/              factors, representations, regressors, the 16-library set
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

## Running it

```bash
make test          # smoke tests: no cluster, no data
make landscape     # covariates for all 16 libraries + the achieved worst |rho|
make analysis      # the full regenerate-every-number pipeline (needs an archived run log)
```

`make landscape` runs today on the pinned ProteinGym 1.3 tables. `make analysis` needs
`results/derived/*.parquet` from a run log — fetch it first, see `data/README.md`. Four of
its stages also write into a manuscript tree that is not part of this repository; they are
carried for provenance and are not in the default chain.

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
