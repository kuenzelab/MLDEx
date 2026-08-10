# data/

**Nothing in this directory is tracked in git.** The run log and the DMS tables live on
Zenodo; this file is the pointer.

| artefact | where | note |
|---|---|---|
| published run log (`MLDEx-145k`) | Zenodo DOI `10.5281/zenodo.XXXXXXX` | 145,148 campaigns, 1,674,288 cycles, CC0 |
| DMS libraries | ProteinGym release 1.3, `DMS_ProteinGym_substitutions.zip` | place the per-library CSVs in `data/libraries/` |
| structures | AlphaFold DB / PDB | `data/structures/`, needed only by the structure-based representations |

```
data/
├── libraries/     # <NAME>.csv, one per library: mutant, DMS_score, Norm_Score_1[, ddG]
└── structures/    # <NAME>.pdb, only for esm_if1 / saprot / prosst / proteinmpnn / slae
```

Override the location with `MLDEX_DATA_DIR`.

**The expansion's simulation is seeded and reproducible** (`global_seed` in
`config/factors.yaml`), unlike the published corpus, for which the archived log is the
primary artefact. See CHANGES.md.
