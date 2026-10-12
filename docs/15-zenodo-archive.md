# 15 — Zenodo archive

The deposit is the primary artefact for the **data**; this repository is the primary artefact
for the **code**. Everything large lives there and nothing large is tracked in git.

> **DOI: `10.5281/zenodo.XXXXXXX`** — reserved on deposit; replace the placeholder in
> `CITATION.cff`, this file and the manuscript once Zenodo issues it.

## Building it

```bash
bash scripts/06_build_archive.sh                 # -> ../mldex_zenodo/mldex-v1.0.0/
bash scripts/06_build_archive.sh ../out --zip    # and a .zip beside it
MLDEX_VERSION=1.1.0 bash scripts/06_build_archive.sh
```

The code snapshot is taken from **git at HEAD**, not from the working copy, so the deposit
records a commit. The script warns if the tree is dirty, because uncommitted work is visible
to you and invisible in the deposit — the one way this can quietly mislead.

Add `--no-raw` to omit the cycle-level logs while iterating on the layout; the reduced parquet
is still included, so the deposit remains usable.

Rebuilding after the DOI is reserved re-compresses 2.5 GB of cycle logs that did not change.
Skip that:

```bash
bash scripts/06_build_archive.sh ../out \
    --reuse-tars ../out/previous/run_log/raw
```

`scripts/06_build_archive.sh` passes every argument after the output directory straight to
`tools/build_zenodo_archive.py`.

Only while the logs are unchanged — it copies the tarballs without re-reading the source.

## Layout

```
mldex-v1.0.0/
├── README.md               the Zenodo landing text
├── MANIFEST.csv            path, bytes, sha256, description — for every file
├── CITATION.cff
├── LICENSE-CODE.txt        MIT
├── LICENSE-DATA.txt        CC BY 4.0
├── code/                   the repository at HEAD
├── data/
│   ├── libraries/          16 DMS libraries, ProteinGym 1.3, unmodified
│   └── structures/         the matching AlphaFold2 structures
├── run_log/
│   ├── mldex_runs.parquet          one row per campaign — start here
│   ├── mldex_runs_thresholds.csv
│   └── raw/{historical,leipzig,patience}.tar.gz
├── derived/                every table the paper reports
├── figures/                every figure, PDF and PNG, paper numbering
└── manuscript/             preprint and supporting information
```

## Why the cycle logs are tarballs

821 loose CSVs make a Zenodo record that cannot be browsed and cannot be downloaded
selectively in any useful way. They are CSV and compress about five to one, so three tarballs
are both smaller and more usable. The reduced run-level parquet sits beside them
uncompressed, at 11 MB, because it is what almost everyone actually wants.

## MANIFEST.csv

Every file, with its size and SHA-256, written as it is copied. It is what makes the deposit
verifiable rather than merely downloadable: a reader can confirm that the table they are
reading is the table that was deposited. The verification snippet is in the deposit's own
README.

## Releasing

1. `bash scripts/06_build_archive.sh --zip` on a clean tree.
2. Check `MANIFEST.csv` and the total size.
3. Create the Zenodo deposit, upload, **reserve the DOI**.
4. Put the reserved DOI into `CITATION.cff`, this file, and the manuscript's data-availability
   statement.
5. Rebuild and re-upload, so the code snapshot quotes its own DOI.
6. Tag the repository with the same version and point the GitHub release at the DOI.

Step 5 is the one people skip. A deposit whose own code says `zenodo.XXXXXXX` is a deposit
that cannot tell a reader where it came from.

## Versioning

Zenodo versions a record under one concept DOI. Use the **concept DOI** in prose ("the
corpus is on Zenodo") and the **version DOI** in a citation that must resolve to the exact
bytes a result was computed from.
