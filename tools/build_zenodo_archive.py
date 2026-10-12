# MLDEx - Assemble the Zenodo deposit: one directory, checksummed, ready to zip
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Assemble the Zenodo deposit: one directory, checksummed, ready to zip.

Everything a reader needs to check a claim or rebuild a figure, and nothing they do not: the
code at this commit, the 16 libraries, the campaign log at both the cycle level and the
campaign level, every derived table, every figure in both formats, and the manuscript.

The cycle-level logs are 2.5 GB of CSV and compress by roughly five to one, so they are
deposited as three tarballs rather than 821 loose files -- a Zenodo record with 821 files is
unusable in a browser. The reduced run-level parquet sits beside them uncompressed, because
it is 11 MB and it is what almost everyone actually wants.

Every file is hashed into MANIFEST.csv as it is copied. The manifest is what makes the
deposit verifiable rather than merely downloadable: a reader can confirm that the table they
are reading is the table that was deposited.

Usage:
    python tools/build_zenodo_archive.py --out /path/to/build --version 1.0.0
    python tools/build_zenodo_archive.py --out /path/to/build --zip
"""
import argparse
import csv
import hashlib
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile

ROOT = pathlib.Path(__file__).resolve().parents[1]


def sha256(path, buf=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(buf), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_tree(src, dst, note, rows, pattern="*"):
    """Copy src into dst, recording every file. Missing sources are reported, not fatal."""
    src = pathlib.Path(src)
    if not src.exists():
        print(f"  [skip] {src} not present")
        return 0
    dst = pathlib.Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for s in sorted(src.rglob(pattern)):
        if not s.is_file():
            continue
        d = dst / s.relative_to(src)
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s, d)
        rows.append((str(d.relative_to(rows.base)), d.stat().st_size, sha256(d), note))
        n += 1
    print(f"  {n:>5} files  {dst.relative_to(rows.base)}")
    return n


def copy_file(src, dst, note, rows):
    src, dst = pathlib.Path(src), pathlib.Path(dst)
    if not src.exists():
        print(f"  [skip] {src} not present")
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    rows.append((str(dst.relative_to(rows.base)), dst.stat().st_size, sha256(dst), note))
    return True


def tar_dir(src, dst_tar, note, rows, reuse_from=None):
    """Tar a directory of cycle logs. Compressed, because they are CSV and they are huge.

    Notes:
        - `reuse_from` copies an identical tarball from a previous build instead of making
          it again. The release procedure rebuilds the deposit after the DOI is reserved,
          and re-compressing 2.5 GB of unchanged cycle logs costs minutes every time. Reuse
          is only safe while the logs have not changed, so it is opt-in.
    """
    src = pathlib.Path(src)
    if not src.exists():
        print(f"  [skip] {src} not present")
        return
    dst_tar = pathlib.Path(dst_tar)
    dst_tar.parent.mkdir(parents=True, exist_ok=True)

    if reuse_from:
        cached = pathlib.Path(reuse_from) / dst_tar.name
        if cached.is_file():
            shutil.copy2(cached, dst_tar)
            size = dst_tar.stat().st_size
            rows.append((str(dst_tar.relative_to(rows.base)), size, sha256(dst_tar),
                         f"{note} (reused)"))
            print(f"  reused     {dst_tar.relative_to(rows.base)}  ({size / 1e6:.0f} MB)")
            return

    n = 0
    with tarfile.open(dst_tar, "w:gz", compresslevel=6) as tf:
        for f in sorted(src.rglob("*")):
            if f.is_file():
                tf.add(f, arcname=str(pathlib.Path(src.name) / f.relative_to(src)))
                n += 1
    size = dst_tar.stat().st_size
    rows.append((str(dst_tar.relative_to(rows.base)), size, sha256(dst_tar),
                 f"{note} ({n} files)"))
    print(f"  {n:>5} files  {dst_tar.relative_to(rows.base)}  ({size / 1e6:.0f} MB)")


class Rows(list):
    """A list of manifest rows that knows the archive root, so paths stay relative."""
    def __init__(self, base):
        super().__init__()
        self.base = pathlib.Path(base)


def git_commit():
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def code_snapshot(dst, rows, commit):
    """Extract `git archive HEAD`, so the deposit carries a commit and not a working copy.

    Notes:
        - An earlier version copied the files `git ls-files` names, which is the working
          copy under a tracked-file filter: uncommitted edits went into the deposit while
          the deposit claimed to record a commit. `git archive` cannot do that.
        - The commit is written into code/COMMIT, because a reader holding only the deposit
          has no other way to find out which commit they are looking at.
    """
    dst = pathlib.Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run(["git", "-C", str(ROOT), "archive", "--format=tar", "HEAD"],
                              capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        print(f"  [error] git archive failed: {exc}", file=sys.stderr)
        raise
    import io
    with tarfile.open(fileobj=io.BytesIO(proc.stdout)) as tf:
        tf.extractall(dst)
    (dst / "COMMIT").write_text(commit + "\n")

    n = 0
    for f in sorted(dst.rglob("*")):
        if not f.is_file():
            continue
        rows.append((str(f.relative_to(rows.base)), f.stat().st_size, sha256(f),
                     "source code"))
        n += 1
    print(f"  {n:>5} files  {dst.relative_to(rows.base)}  (commit {commit[:12]})")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="directory to build the deposit in")
    ap.add_argument("--version", default="1.0.0")
    ap.add_argument("--zip", action="store_true", help="also write <out>.zip")
    ap.add_argument("--no-raw", action="store_true",
                    help="omit the cycle-level logs (2.5 GB); the parquet is still included")
    ap.add_argument("--reuse-tars", metavar="DIR",
                    help="copy the cycle-log tarballs from a previous build's run_log/raw/ "
                         "instead of re-compressing them; only valid while the logs are "
                         "unchanged")
    a = ap.parse_args()

    out = pathlib.Path(a.out).resolve() / f"mldex-v{a.version}"
    if out.exists():
        print(f"{out} already exists; remove it first", file=sys.stderr)
        return 1
    out.mkdir(parents=True)
    rows = Rows(out)

    commit = git_commit()
    print(f"code (commit {commit[:12]})")
    code_snapshot(out / "code", rows, commit)

    print("data")
    copy_tree(ROOT / "data" / "libraries", out / "data" / "libraries",
              "ProteinGym 1.3 DMS library", rows)
    copy_tree(ROOT / "data" / "structures", out / "data" / "structures",
              "ProteinGym AF2 structure", rows)

    print("run log")
    copy_file(ROOT / "results/derived/mldex_runs.parquet",
              out / "run_log" / "mldex_runs.parquet",
              "reduced run log, one row per campaign", rows)
    copy_file(ROOT / "results/derived/mldex_runs_thresholds.csv",
              out / "run_log" / "mldex_runs_thresholds.csv",
              "per-library endpoint thresholds", rows)
    if not a.no_raw:
        for name, note in (("historical", "cycle-level logs, first campaign"),
                           ("leipzig", "cycle-level logs, resumed campaign"),
                           ("patience", "cycle-level logs, patience-free arm")):
            tar_dir(ROOT / "results/analysis_input" / name,
                    out / "run_log" / "raw" / f"{name}.tar.gz", note, rows,
                    reuse_from=a.reuse_tars)

    print("derived tables")
    copy_tree(ROOT / "results/derived/final", out / "derived",
              "derived result table", rows)
    copy_tree(ROOT / "tables", out / "derived" / "landscape",
              "landscape covariates and library selection", rows, "*.csv")

    print("figures")
    copy_tree(ROOT / "manuscript/figures_for_submission", out / "figures",
              "figure, as published", rows)

    print("manuscript")
    for src, note in ((ROOT / "manuscript/preprint/preprint.pdf", "preprint"),
                      (ROOT / "manuscript/preprint/supporting_information.pdf",
                       "supporting information")):
        copy_file(src, out / "manuscript" / src.name, note, rows)

    print("metadata")
    for name in ("CITATION.cff",):
        copy_file(ROOT / name, out / name, "citation metadata", rows)
    copy_file(ROOT / "LICENSE", out / "LICENSE-CODE.txt", "licence, code (MIT)", rows)
    copy_file(ROOT / "LICENSE-DATA", out / "LICENSE-DATA.txt",
              "licence, data (CC BY 4.0)", rows)
    copy_file(ROOT / "docs" / "zenodo-readme.md", out / "README.md",
              "deposit description", rows)

    manifest = out / "MANIFEST.csv"
    with open(manifest, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "bytes", "sha256", "description"])
        w.writerows(sorted(rows))

    total = sum(r[1] for r in rows)
    print(f"\n{len(rows)} files, {total / 1e9:.2f} GB -> {out}")
    print(f"commit {commit}")

    if a.zip:
        archive = shutil.make_archive(str(out), "zip", root_dir=out.parent,
                                      base_dir=out.name)
        print(f"zip {archive}  ({os.path.getsize(archive) / 1e9:.2f} GB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
