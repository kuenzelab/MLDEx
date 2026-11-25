# 03 Data

MLDEx uses 16 deep mutational scanning libraries from ProteinGym release 1.3. We did not
re-measure, re-normalise or re-score anything. Each library CSV here is the ProteinGym
assay CSV with a shorter file name, so you can check everything against the original
release.

## Downloading

```bash
bash scripts/01_get_data.sh
```

The script downloads three files from Zenodo record
[15293562](https://doi.org/10.5281/zenodo.15293562) (ProteinGym 1.3), checks their MD5
sums, unpacks them and runs `tools/prepare_libraries.py`. That program extracts the assays
we use and compares each variant count with `config/libraries.yaml`. If a count doesn't
match, the script stops, because it means the download is not release 1.3, and the library
set was chosen based on 1.3.

| File | MD5 |
|---|---|
| `DMS_ProteinGym_substitutions.zip` | `ca1a4d46941ef33cc972245347118c7d` |
| `DMS_substitutions.csv` | `c434631737013fceb56efc98056151e0` |
| `ProteinGym_AF2_structures.zip` | `442881616899de02cd1c1b0a57badd37` |

## Folder layout

```
data/
├── libraries/     <NAME>.csv   columns: mutant, mutated_sequence, DMS_score, DMS_score_bin
├── structures/    <NAME>.pdb   AlphaFold2 models, only needed by structure-based representations
└── raw/           the original download, kept so the preparation can be checked again
```

You can change the locations with `MLDEX_DATA_DIR` (libraries) and `MLDEX_PDB_DIR`
(structures). Neither folder is tracked in git.

## The 16 libraries

"Targets" is the number of variants in the top 0.1 percentile, which is the primary
endpoint, i.e. what a campaign is trying to find. Some libraries have as few as 3.

| Library | ProteinGym assay | Type | Variants | Top-0.1% targets |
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

Together that is 1,613,795 variants. Library sizes range from 2,638 to 536,962, a 200-fold
range, which was intentional.

## Features

Campaigns never read the library CSVs inside the loop. Each `(library, representation)`
pair is encoded once into a cached matrix, and every campaign using that pair memory-maps
it:

```
cache/<LIBRARY>__<representation>.X.npy
```

The 448 pairs take up about 694 GB in total, so the cache is built in a separate step that
can be sharded (`--encode-only`), and it is not distributed. The cheap representations
(one-hot, BLOSUM, Georgiev, Kidera, physicochemical) are rebuilt in seconds from the CSV
alone. Language-model and structure-based features need a GPU and the right checkpoint; see
[06 Running campaigns](06-running-campaigns.md).
