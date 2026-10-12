# Task 0 — library selection gate (Story B)

**Status: GO on the floor result, NO-GO on the ceiling as currently scoped.**
Two blockers, one of them scientific. Details in §5. Nothing has been restructured; this is
the approval gate.

---

## 1. Project name — DECIDED

**`MLDEx`**, chosen by the author.

| role | form |
|---|---|
| repository | `mldex` (github.com/Zadak-H/mldex) |
| Python package | `mldex` |
| import | `from mldex.simulation import ...` |
| released corpus | `MLDEx-145k` |
| display / prose | MLDEx |

Reads as "MLDE experiments" or "MLDE extended"; short, unambiguous in this field, and
carries no claim that a result has to justify. Every occurrence of the legacy name `MAP` is
replaced with this in Task 1. My earlier proposals (`campaignbench`, `landscape-lens`,
`decisionscape`) are dropped.

## 2. Inventory of the current libraries

Computed from the DMS tables, not quoted. `analysis/landscape_covariates.py`.

| library | ProteinGym ID | size | targets @0.95 | density /10⁵ | multi-mut | max order | positions | assay |
|---|---|---|---|---|---|---|---|---|
| GFP | `GFP_AEQVI_Sarkisyan_2016` | 51,714 | 80 | 154.7 | 97.9% | 15 | 233 | fluorescence |
| PHOT | `PHOT_CHLRE_Chen_2023` | 167,511 | 2 | 1.19 | 98.7% | 15 | 118 | fluorescence |
| RASK | `RASK_HUMAN_Weng_2022_binding-DARPin_K55` | 24,873 | 3 | 12.1 | 87.6% | 2 | 187 | binding (yeast growth) |
| YAP1 | `YAP1_HUMAN_Araya_2012` | 10,075 | 2 | 19.9 | 96.4% | 2 | 34 | peptide binding |
| GB1 | `SPG1_STRSG_Wu_2016` | 149,360 | 1 | 0.67 | 99.9% | 4 | **4** | binding (IgG) |

GB1 is the only combinatorial library in the set. The four benchmark libraries are all
substitution scans — which is the design the paper already flags as a limitation, and the
thing the expansion exists to fix.

**Source pinning.** All five come from ProteinGym, archive
`DMS_ProteinGym_substitutions.zip`, MD5 recorded in `config/libraries.yaml`. The local reference
table lists per-assay `ProteinGym_version` of 0.1 or 1.0 (the release each assay entered),
not 1.3; the 1.3 pin refers to the archive. Worth confirming before the expansion pins a
release for 16 libraries.

---

## 3. Landscape covariates — measured

New module, cluster-independent, computed from DMS tables alone. Every covariate is
measurable *before* a campaign, which the ceiling claim requires or it is circular.

| library | epistasis (rank) | coverage | local optima /10⁵ | connected | navigability | seed→target | budget frac |
|---|---|---|---|---|---|---|---|
| GB1 | 0.807 | 100% | 124 | 1.00 | 0.967 | 8 | 3.3% |
| GFP | 0.621 | 84% | 11,800 | **0.42** | 0.643 | 6 | 9.7% |
| PHOT | **n/a** | **0.0006%** | 47 | 1.00 | 0.013 | 10 | 3.0% |
| RASK | 0.049 | 96% | 44 | 1.00 | 0.254 | 4 | 20.1% |
| YAP1 | 0.248 | 89% | 586 | 1.00 | 0.360 | 4 | 49.6% |

Three findings here matter more than the numbers:

**PHOT cannot supply an epistasis value at all.** Of its 165,407 multi-mutants, exactly one
has all its constituent single mutants measured — coverage 6×10⁻⁶. The library that carries
two headline claims in the current paper is a hole in any covariate model. This is a
property of the assay's design, not of our pipeline, and no amount of compute fixes it.

**GFP is 42% connected.** Over half its variants have no measured Hamming-1 neighbour, so
its ruggedness and navigability rest on a minority of the library. Its apparent ruggedness
(11,800 local optima per 10⁵, two orders above the others) is partly a statement about
ProteinGym's sampling.

**Epistasis had to be measured on ranks.** An additive model on a linear fitness scale
returns 1−R² = 45 for GB1, which says the linear-additive model is wrong for that assay, not
that GB1 is 45× more epistatic than anything else. ProteinGym normalises each assay
separately, so only a monotone-invariant metric is comparable across libraries. Recorded in
the module docstring.

---

## 4. Decorrelation — the actual verdict

Spearman across the libraries where each pair is measurable (n = 4–5).

|  | size | density | budget frac | epistasis | local opt | navig | seed→tgt |
|---|---|---|---|---|---|---|---|
| **size** | 1.00 | −0.60 | **−1.00** | **+0.80** | −0.20 | −0.10 | **+0.95** |
| **density** | −0.60 | 1.00 | +0.60 | −0.20 | +0.60 | 0.00 | −0.56 |
| **budget frac** | −1.00 | +0.60 | 1.00 | −0.80 | +0.20 | +0.10 | −0.97 |
| **epistasis** | +0.80 | −0.20 | −0.80 | 1.00 | +0.40 | **+1.00** | **+0.95** |

### Is epistasis decorrelated from library size?

**No.** ρ = **+0.80** (n = 4 — PHOT is unmeasurable). Worse, epistasis is perfectly
rank-correlated with navigability (ρ = +1.00) and near-perfectly with seed-to-target
distance (+0.95), and size with seed-to-target at +0.95. Budget fraction is −1.00 with size
by construction, since it *is* a function of size.

Every candidate driver in the present corpus lies on one line. This is the same
collinearity the paper already reports for density/size/budget, and the new covariates do
not break it — they join it.

**With n = 4, ρ = 0.80 is one rank swap from 1.0 and carries no confidence interval worth
quoting.** The correct reading is not "epistasis correlates with size in nature"; it is
"nothing in the current set separates them, and the expansion must be chosen to separate
them or the ceiling analysis is unidentifiable at 16 libraries exactly as it is at 4."

---

## 5. Blockers

### Blocker 1 — data (hard, mechanical)

The gate asks for a 16-library covariate correlation table computed from the DMS tables.
**Only 5 tables are on disk and this machine has no network access.** The local
`DMS_substitutions-reference.csv` holds 10 assays, not ProteinGym's full catalogue.

I have therefore not invented rows for 16 libraries. Size, target count and epistasis for a
library we do not have cannot be stated without fabricating them, and the target count at a
0.95-of-maximum endpoint is not a published quantity for any of them — it is computed.

What exists instead, and is ready to run the moment the archive is present:

- `analysis/landscape_covariates.py` — computes every covariate above from a DMS table.
  Validated: reproduces the known target counts (GB1 = 1, YAP1 = 2, GFP = 80).
- `analysis/select_libraries.py` — picks the k-subset **minimising the worst pairwise
  |ρ|** among the covariates, under hard constraints (≥8 combinatorial, ≥2 per assay type,
  the four run libraries pinned). Currently exits with the honest message that a pool of 5
  cannot yield 16.

**To unblock:** fetch `DMS_ProteinGym_substitutions.zip` (release 1.3, ~1–2 GB) to
`Data/Protein_Gym_Datasets/`, then `landscape_covariates.py` over the pool and
`select_libraries.py -k 16`. No cluster needed; a laptop and a download.

### Blocker 2 — scientific (the one that needs your decision)

**Combinatorial libraries are where MLDE is deployed, and ProteinGym is mostly substitution
scans.** Of the ten assays in the local reference table, exactly one (`SPG1_STRSG_Wu_2016`,
GB1 4-site) is a saturation-combinatorial library. The canonical combinatorial landscapes —
TrpB 4-site, PhoQ 4-site, ParD/ParE — are **not** in ProteinGym's substitution set and would
have to be ingested from their primary publications, each with its own score convention,
normalisation and WT definition.

That is a real cost and it changes the shape of the work: "add 12 ProteinGym libraries" is a
download; "assemble 12 combinatorial landscapes" is a data-engineering project with a
per-library curation decision that the paper would then have to defend — and the paper's own
third conclusion is that preprocessing decisions can silently decide a benchmark.

I also cannot verify the Li et al. 2025 landscape list from here (no network, not in the
local sources). Naming an overlap subset would be guessing, and the earlier citation pass on
this project established that guessing is not acceptable. That list needs to come from the
paper.

---

## 6. Recommendation

**Proceed with the floor, restructure the repo, and re-scope the ceiling.**

The floor result is safe and does not depend on any of this: decision-ranking is
library-dependent, density is ruled out as sole explanation, the batch/budget rule holds.
Sixteen libraries make it stronger regardless of how they are chosen.

For the ceiling, the honest options are:

1. **Full ceiling (expensive, highest value).** Ingest 8–10 genuine combinatorial landscapes
   from primary sources plus the ProteinGym combinatorials. Only this can decorrelate
   epistasis from size, because combinatorial libraries break the coupling by construction:
   a 4-site library is small *and* can be highly epistatic, which no substitution scan in
   ProteinGym is. Needs the curation work above.

2. **Restricted ceiling (recommended fallback).** State the covariate model as explicitly
   exploratory on a set chosen to maximise decorrelation among whatever is obtainable, and
   pre-register the achieved worst-|ρ| as a *reported quantity* — so the paper says "this
   design identifies a covariate model to worst-|ρ| = X" rather than claiming a model it
   cannot support. `select_libraries.py` reports exactly that number.

3. **Drop the ceiling.** Ship the floor across 16 libraries.

My recommendation is **2**, moving to **1** if the combinatorial curation turns out cheaper
than it looks. Option 2 is the only one that is honest at the sample size actually available
and still leaves the ceiling claim testable.

---

## 7. What I need from you before Task 1

1. **Approve the name** `campaignbench`, or pick another.
2. **Decide the ceiling scope** — option 1, 2 or 3 above.
3. **Unblock the data**: confirm whether the ProteinGym 1.3 archive can be fetched to this
   machine, and supply the Li et al. 2025 landscape list if the overlap subset is wanted.
4. **Confirm the pinned set**: keep GFP/PHOT/RASK/YAP1 pinned into the 16 (extends the
   corpus) or let the selector drop them (better decorrelation, but the existing 145k-run
   corpus stops being a subset of the expansion).

I have not touched the repository structure. Task 1 begins on approval.
