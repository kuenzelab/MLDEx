# MLDEx - Stamp the canonical MLDEx header onto every script in the repository
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Stamp the canonical MLDEx header onto every script in the repository.

Every source file carries the same five-line block: what the file does, the project it
belongs to, how to cite it, and the licence. Nothing else. Any pre-existing leading comment
block is replaced, because that block is exactly what drifts -- stale authors, stale paths,
a purpose line that no longer matches the code.

The one-line purpose is taken from the module docstring where there is one, otherwise from
the first line of the block being replaced, so no description is invented here. A file whose
purpose cannot be recovered is reported rather than stamped with a guess.

Docstrings are never touched. They hold the methodological rationale that an earlier cleanup
pass deliberately lifted out of inline comments, and that record is worth more than tidiness.

Python files are re-parsed after the edit and the AST compared with the original, so a stamp
that changed behaviour cannot be written.

Usage:
    python tools/stamp_headers.py --check     report what would change, write nothing
    python tools/stamp_headers.py --write     apply
"""
import argparse
import ast
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

PROJECT = "MLDEx"
TAGLINE = ("a factorial benchmark of machine-learning-guided directed evolution\n"
           "#          across protein fitness landscapes")
URL = "https://github.com/Zadak-H/mldex"
CITE = ("SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of\n"
        "#          Machine-Learning-Guided Directed Evolution Across Protein Fitness\n"
        "#          Landscapes. 2026. See CITATION.cff.")
LICENSE = "MIT"

SKIP_DIRS = {".git", "__pycache__", "backups", "results", "data", "manuscript",
             "figures", "tables", ".pytest_cache", "envs", "archive"}
SUFFIXES = {".py", ".sh", ".sbatch", ".yaml", ".yml", ".lua"}
EXTRA_FILES = {"Makefile"}


def marker(path) -> str:
    """The line-comment token for this file type. Lua is the only non-hash source here."""
    return "--" if path.suffix == ".lua" else "#"


def header(purpose: str, c: str = "#") -> str:
    """Build the canonical block. `purpose` is one line, no trailing period."""
    pad = " " * len(c)
    tag = TAGLINE.replace("#", c)
    cite = CITE.replace("#", c)
    return (f"{c} {PROJECT} - {purpose}\n"
            f"{c}\n"
            f"{c} Part of: {PROJECT}, {tag}.\n"
            f"{c}{pad}         {URL}\n"
            f"{c} Cite:    {cite}\n"
            f"{c} License: {LICENSE}\n")


def split_preamble(lines, stop_directives, c="#"):
    """Return (prefix, old_comments, body).

    `prefix` is the shebang and any encoding line, which must stay on line 1. `old_comments`
    is the leading comment block to be replaced. `body` is everything from the first line
    that is neither a comment nor blank -- or from the first directive in `stop_directives`,
    which in a Slurm script is `#SBATCH` and is code wearing a comment's clothes.

    Notes:
        - A blank line inside the leading block is absorbed, so a header split across two
          paragraphs is replaced as one unit; a blank line that ends the block is not, so the
          separation between header and code is re-created rather than inherited.
    """
    i = 0
    prefix = []
    if i < len(lines) and lines[i].startswith("#!"):
        prefix.append(lines[i])
        i += 1
    if i < len(lines) and re.match(r"^#.*coding[:=]", lines[i]):
        prefix.append(lines[i])
        i += 1
    old, pending = [], []
    while i < len(lines):
        ln = lines[i]
        if any(ln.startswith(d) for d in stop_directives):
            break
        if ln.strip() == "":
            pending.append(ln)
            i += 1
            continue
        if ln.startswith(c):
            old.extend(pending)
            pending = []
            old.append(ln)
            i += 1
            continue
        break
    return prefix, old, lines[i:]


def purpose_from_docstring(text: str):
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    doc = ast.get_docstring(tree)
    if not doc:
        return None
    return doc.strip().splitlines()[0].strip()


def purpose_from_comments(old):
    for ln in old:
        s = ln.lstrip("#-").strip()
        if not s:
            continue
        low = s.lower()
        if low.startswith(("author:", "license:", "licence:", "part of:", "cite:",
                           "copyright", "todo", "-*-")):
            continue
        if set(s) <= set("-=_# ") or not any(ch.isalpha() for ch in s):
            continue
        return s
    return None


def tidy(purpose: str) -> str:
    """One line, no trailing period, no leading project name, first letter as written."""
    p = " ".join(purpose.split())
    p = re.sub(r"^(MLDEx|mldex)\s*[-:—]\s*", "", p)
    p = p.rstrip(".")
    if len(p) > 86:
        cut = p[:86].rsplit(" ", 1)[0]
        p = cut
    return p


def process(path: pathlib.Path):
    """Return (new_text, purpose) or (None, reason)."""
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    c = marker(path)
    stop = ("#SBATCH",) if path.suffix == ".sbatch" else ()
    prefix, old, body = split_preamble(lines, stop, c)

    purpose = None
    if path.suffix == ".py":
        purpose = purpose_from_docstring(text)
    if not purpose:
        purpose = purpose_from_comments(old)
    if not purpose:
        return None, "no purpose line found"
    purpose = tidy(purpose)

    new = "".join(prefix) + header(purpose, c) + "\n" + "".join(body)

    if path.suffix == ".py":
        try:
            before = ast.dump(ast.parse(text))
            after = ast.dump(ast.parse(new))
        except SyntaxError as exc:
            return None, f"does not parse: {exc}"
        if before != after:
            return None, "AST changed -- refusing to write"
    return new, purpose


def iter_files():
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        if any(part in SKIP_DIRS for part in p.relative_to(ROOT).parts):
            continue
        if p.suffix in SUFFIXES or p.name in EXTRA_FILES:
            yield p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if not (a.write or a.check):
        ap.error("pass --check or --write")

    changed = skipped = same = 0
    for p in iter_files():
        rel = p.relative_to(ROOT)
        new, info = process(p)
        if new is None:
            print(f"SKIP  {rel}: {info}")
            skipped += 1
            continue
        if new == p.read_text(encoding="utf-8"):
            same += 1
            continue
        changed += 1
        print(f"STAMP {rel}: {info}")
        if a.write:
            p.write_text(new, encoding="utf-8")
    print(f"\n{changed} stamped, {same} already current, {skipped} skipped")
    return 1 if skipped else 0


if __name__ == "__main__":
    sys.exit(main())
