# data/

**Nothing in this directory is tracked in git.** This file is the pointer.

```bash
bash scripts/01_get_data.sh
```

downloads ProteinGym release 1.3 from Zenodo, verifies each archive's MD5, and prepares the
16 libraries named in `config/libraries.yaml`, checking every variant count against the
recorded value.

```
data/
├── libraries/     <NAME>.csv  — the ProteinGym assay CSV, unmodified
├── structures/    <NAME>.pdb  — AlphaFold2; only the structure-based representations need it
└── raw/           the untouched download, kept so the derivation can be re-checked
```

| artefact | where |
|---|---|
| DMS libraries and structures | ProteinGym 1.3, [10.5281/zenodo.15293562](https://doi.org/10.5281/zenodo.15293562) |
| the campaign run log | Zenodo, `10.5281/zenodo.23320790` |

Override the location with `MLDEX_DATA_DIR` (libraries) and `MLDEX_PDB_DIR` (structures).

Full provenance, including which libraries were requested but are not in release 1.3:
[docs/03-data.md](../docs/03-data.md) and
[docs/library-verification.md](../docs/library-verification.md).
