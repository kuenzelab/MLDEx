# 03 — Data

MLDEx benchmarks on 16 deep mutational scanning libraries from **ProteinGym release 1.3**.
Nothing is re-measured, re-normalised or re-scored: a library CSV in this project is the
ProteinGym assay CSV under a shorter filename, so any claim here can be checked against the
upstream release directly.

## Getting it

```bash
bash scripts/01_get_data.sh
```

Downloads three archives from Zenodo record [15293562](https://doi.org/10.5281/zenodo.15293562)
(ProteinGym 1.3), verifies each MD5, unpacks them, and runs `tools/prepare_libraries.py`,
which copies out the named assays and checks every variant count against
`config/libraries.yaml`. A count that disagrees stops the script: it means the download is
not release 1.3, and the library set was selected against 1.3.

| archive | MD5 |
|---|---|
| `DMS_ProteinGym_substitutions.zip` | `ca1a4d46941ef33cc972245347118c7d` |
| `DMS_substitutions.csv` | `c434631737013fceb56efc98056151e0` |
| `ProteinGym_AF2_structures.zip` | `442881616899de02cd1c1b0a57badd37` |

## Layout

```
data/
├── libraries/     <NAME>.csv  — mutant, mutated_sequence, DMS_score, DMS_score_bin
├── structures/    <NAME>.pdb  — AlphaFold2, needed only by structure-based representations
└── raw/           the untouched download, kept so the derivation can be re-checked
```

Override the root with `MLDEX_DATA_DIR` (libraries) and `MLDEX_PDB_DIR` (structures). Neither
directory is tracked in git.

## The 16 libraries

"Targets" is the number of variants in the top 0.1 percentile — the primary endpoint. It is
what a campaign is searching for, and it is as low as 3.

| library | ProteinGym assay | type | variants | top-0.1% targets |
|---|---|---|---|---|
| AAV2 | `CAPSD_AAV2S_Sinai_2021` | combinatorial | 42,328 | 43 |
| BLAT | `BLAT_ECOLX_Firnberg_2014` | substitution | 4,783 | 11 |
| GB1 | `SPG1_STRSG_Wu_2016` | combinatorial | 149,360 | 150 |
| GB1pairs | `SPG1_STRSG_Olson_2014` | combinatorial | 536,962 | 537 |
| GCN4 | `GCN4_YEAST_Staller_2018` | combinatorial | 2,638 | 3 |
| GFP | `GFP_AEQVI_Sarkisyan_2016` | substitution | 51,714 | 52 |
| GRB2 | `GRB2_HUMAN_Faure_2021` | combinatorial | 63,366 | 64 |
| HIS7 | `HIS7_YEAST_Pokusaeva_2019` | combinatorial | 496,137 | 497 |
| PABP | `PABP_YEAST_Melamed_2013` | combinatorial | 37,708 | 38 |
| PARD3 | `F7YBW8_MESOW_Aakre_2015` | combinatorial | 9,192 | 10 |
| PARD3b | `F7YBW8_MESOW_Ding_2023` | combinatorial | 7,922 | 8 |
| PHOT | `PHOT_CHLRE_Chen_2023` | substitution | 167,529 | 168 |
| RASK | `RASK_HUMAN_Weng_2022_binding-DARPin_K55` | substitution | 24,873 | 25 |
| STAB1 | `UBE4B_HUMAN_Tsuboyama_2023_3L1X` | combinatorial | 3,622 | 4 |
| STAB2 | `HECD1_HUMAN_Tsuboyama_2023_3DKM` | combinatorial | 5,586 | 6 |
| YAP1 | `YAP1_HUMAN_Araya_2012` | substitution | 10,075 | 11 |

1,613,795 variants in total, spanning 2,638 to 536,962 — a 200-fold range, deliberately.

## Why these 16

Not because they are the 16 best-known assays. They were chosen to **break the collinearity**
that made an earlier four-library set unusable for the question "does a landscape property
predict which decision matters?".

In the four-library set every candidate covariate moved together: epistasis with library size
at Spearman +0.80, epistasis with navigability at +1.00. Any model on those covariates is
unidentifiable, and simply adding twelve more libraries would not have fixed it — more
libraries drawn the same way reproduce the same correlation. The set had to be chosen
*against* the collinearity, which meant deliberately including libraries that are **small and
combinatorial** (ParD/ParE, GCN4, the two stability domains), a cell the earlier set had
empty.

It worked: epistasis versus size is now **−0.10**, and the worst pairwise |ρ| over all
covariate pairs is **0.567** (epistasis versus number of local optima).

The selection procedure, the covariates it optimises over, and the gate it had to pass are in
[library-selection-gate.md](library-selection-gate.md). Per-library verification against the
ProteinGym catalogue — including the seven requested libraries that are **not** in release
1.3, and were not silently substituted — is in
[library-verification.md](library-verification.md).

## Features

A campaign never reads a library CSV in its inner loop. Each `(library, representation)` pair
is encoded once into a cached matrix and every campaign over that pair memory-maps it:

```
cache/<LIBRARY>__<representation>.X.npy
```

All 448 pairs together are about 694 GB, which is why the cache is built as a separate,
shardable step (`--encode-only`) and never shipped. Cheap representations — one-hot, BLOSUM,
Georgiev, Kidera, physicochemical — are regenerated in seconds and need nothing but the CSV.
Language-model and structure-based features need a GPU and the relevant checkpoint; see
[06 — Running campaigns](06-running-campaigns.md).

## What is not in git

Nothing large. No CSV, parquet, npy, PDF or log is tracked. The run log and the derived tables
are on Zenodo ([15 — Zenodo archive](15-zenodo-archive.md)); the libraries come from
ProteinGym. `data/` holds a pointer file and nothing else.
