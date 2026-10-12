# MLDEx - Turn a ProteinGym download into the 16 named MLDEx libraries
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Turn a ProteinGym download into the 16 named MLDEx libraries.

ProteinGym ships one CSV per assay, named by its DMS identifier, and one predicted structure
per protein, named by the UniProt part of that identifier. MLDEx refers to libraries by short
names (GFP, YAP1, GB1pairs, ...), and the mapping between the two lives in exactly one place:
`config/libraries.yaml`. This copies the files that mapping names and verifies each one.

Nothing is transformed. A library CSV is the ProteinGym assay CSV under a different filename,
so a reader can check any claim about the data against the upstream release directly.

The row count recorded in `libraries.yaml` is checked against the file. A mismatch means the
ProteinGym release is not 1.3, and the campaign's library selection was made against 1.3 --
so this stops rather than silently benchmarking a different corpus.

Usage:
    python tools/prepare_libraries.py --raw data/raw --out data
"""
import argparse
import pathlib
import shutil
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="directory holding the unzipped download")
    ap.add_argument("--out", required=True, help="data directory to populate")
    ap.add_argument("--libraries", default=str(ROOT / "config" / "libraries.yaml"))
    ap.add_argument("--allow-count-mismatch", action="store_true",
                    help="copy anyway when a row count disagrees with libraries.yaml")
    a = ap.parse_args()

    raw = pathlib.Path(a.raw)
    dms_dir = raw / "unz_dms" / "DMS_ProteinGym_substitutions"
    pdb_dir = raw / "unz_str" / "ProteinGym_AF2_structures"
    out_lib = pathlib.Path(a.out) / "libraries"
    out_str = pathlib.Path(a.out) / "structures"
    out_lib.mkdir(parents=True, exist_ok=True)
    out_str.mkdir(parents=True, exist_ok=True)

    spec = yaml.safe_load(pathlib.Path(a.libraries).read_text())
    problems = []

    for lib in spec["libraries"]:
        name, dms_id = lib["name"], lib["dms_id"]
        src = dms_dir / f"{dms_id}.csv"
        if not src.exists():
            problems.append(f"{name}: {src} not found")
            continue
        with src.open() as fh:
            n_rows = sum(1 for _ in fh) - 1
        if n_rows != lib["n_variants"] and not a.allow_count_mismatch:
            problems.append(f"{name}: {n_rows} variants, libraries.yaml says "
                            f"{lib['n_variants']} -- wrong ProteinGym release?")
            continue
        shutil.copyfile(src, out_lib / f"{name}.csv")

        # The structure is named by the protein, not the assay: the first two
        # underscore-separated fields of the DMS identifier.
        uniprot = "_".join(dms_id.split("_")[:2])
        pdb = pdb_dir / f"{uniprot}.pdb"
        if pdb.exists():
            shutil.copyfile(pdb, out_str / f"{name}.pdb")
        else:
            problems.append(f"{name}: structure {pdb.name} not found "
                            "(only the structure-based representations need it)")
        print(f"[prepare] {name:9s} {n_rows:>7,} variants  <- {dms_id}")

    if problems:
        print("\n[prepare] problems:", file=sys.stderr)
        for p in problems:
            print(f"  {p}", file=sys.stderr)
        return 1
    print(f"\n[prepare] {len(spec['libraries'])} libraries ready in {out_lib}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
