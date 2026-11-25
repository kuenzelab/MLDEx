# data/

The contents of this folder are not tracked in git. To fill it, run

```bash
bash scripts/01_get_data.sh
```

This downloads ProteinGym release 1.3 from Zenodo, checks the MD5 of each archive, and
prepares the 16 libraries listed in `config/libraries.yaml`. For every library the number
of variants is compared with the expected count.

Afterwards the folder looks like this:

```
data/
├── libraries/     <NAME>.csv   ProteinGym assay CSV, unchanged
├── structures/    <NAME>.pdb   AlphaFold2 models, only used by the structure-based representations
└── raw/           the original download, kept so the preparation can be checked again
```

| What | Source |
|---|---|
| DMS libraries and structures | ProteinGym 1.3, [10.5281/zenodo.15293562](https://doi.org/10.5281/zenodo.15293562) |
| Campaign run log | Zenodo, `10.5281/zenodo.23320790` |

To keep the data somewhere else, set `MLDEX_DATA_DIR` (libraries) and `MLDEX_PDB_DIR`
(structures).

More on where the data come from, including the libraries we wanted but which are not part
of release 1.3, is in [docs/03-data.md](../docs/03-data.md) and
[docs/library-verification.md](../docs/library-verification.md).
