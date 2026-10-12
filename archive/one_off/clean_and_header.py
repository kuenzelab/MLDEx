# MLDEx - Cleanup pass for the MLDEx migration
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Cleanup pass for the MLDEx migration.

The work order asks for every script to lose its inline comments and commented-out code,
with one exception that matters more than the rule: a comment documenting a statistical or
methodological decision must not be deleted, it must move into the docstring. Those comments
are the only record of why the analysis is the way it is -- why CR2 is applied, why the seed
pool sort was changed, why the at-target exclusion is anticonservative rather than
conservative -- and losing them would cost more than the tidiness gains.

So this does three things and verifies the third.

1. Classify every real comment token. A comment is LIFTED if it names a statistical or
   methodological concept, or if it is long enough to be prose rather than a label; it is
   KEPT IN PLACE if it is a tool directive (noqa, type, pragma, fmt); otherwise it is
   DROPPED. The classifier errs towards lifting, because a lifted triviality is noise and a
   dropped rationale is unrecoverable.

2. Move lifted text into the enclosing function or class docstring under a `Notes:` heading,
   or into the module docstring for comments at module level, creating a docstring where
   none exists.

3. Prove the edit changed no behaviour, by comparing the AST before and after with all
   docstrings stripped out. If the two differ in any way the file is not written and the
   failure is reported. Docstring content is excluded from the comparison precisely because
   that is the one thing this pass is allowed to change.

The header is prepended after any shebang and encoding line, which must stay first for the
file to remain executable and correctly decoded.

Notes:
    - Strip incidental comments, lift methodological ones into docstrings, add the file
      header.
    - Python source -> same source, same AST, comments relocated; refuses to write on
      AST drift.
    - A comment naming any of these is a methodological record, not a label.
"""

from __future__ import annotations

import argparse
import ast
import io
import re
import sys
import tokenize
from pathlib import Path

KEYWORDS = re.compile(
    r"\b("
    r"anticonserv|conservativ|bias|biased|unbiased|confound|collinear|attenuat|"
    r"cluster|bootstrap|wild|permut|sign-flip|randomis|randomiz|"
    r"cr2|cr3|sandwich|robust|leverage|small-sample|quantile|"
    r"holm|bonferroni|multiplicity|family-wise|fwer|alpha|power|resolution|mde|"
    r"censor|truncat|survivor|informative|missing|complete-case|"
    r"shrink|empirical-bayes|eb |tau|heterogen|cochran|i2|i\^2|"
    r"seed|sort|stable|tie-break|reproduc|deterministic|"
    r"epistas|ruggedness|navigab|density|landscape|"
    r"endpoint|threshold|percentile|matched|budget|assay|cycle|"
    r"spearman|pearson|kendall|wilson|binomial|mcnemar|gee|glmm|logit|log-odds|"
    r"collapsib|risk-difference|freeman|arcsine|deviance|"
    r"variance|std|stderr|standard error|interval|confidence|"
    r"normalis|normaliz|scale|transform|"
    r"why|because|reason|deliberate|intentional|note that|caveat|"
    r"wrong|bug|incorrect|fails|failure|artefact|artifact"
    r")\b", re.I)

DIRECTIVE = re.compile(r"^#\s*(noqa|type:|pragma|fmt:|isort:|mypy:|pylint|flake8)", re.I)
SHEBANG = re.compile(r"^#!")
CODING = re.compile(r"coding[:=]\s*([-\w.]+)")
MIN_WORDS_TO_LIFT = 12


def classify(text: str) -> str:
    """'keep' (tool directive), 'lift' (methodological), or 'drop'."""
    s = text.strip()
    if DIRECTIVE.match(s) or SHEBANG.match(s) or CODING.search(s):
        return "keep"
    body = s.lstrip("#").strip()
    if not body:
        return "drop"
    if KEYWORDS.search(body):
        return "lift"
    if len(body.split()) >= MIN_WORDS_TO_LIFT:
        return "lift"
    return "drop"


def _strip_docstrings(tree: ast.AST) -> ast.AST:
    """Delete every docstring so an AST comparison ignores exactly what we may change.

    Deleted, not blanked. Blanking makes the comparison sensitive to whether a docstring
    EXISTS, and this pass adds one to any scope that owned a lifted comment and had none --
    so a blanking check reports "AST CHANGED" for every such file and refuses correct
    edits. Deleting makes presence invisible and leaves every executable statement compared.
    """
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            body = getattr(node, "body", None)
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                del body[0]
    return tree


def ast_signature(src: str) -> str:
    return ast.dump(_strip_docstrings(ast.parse(src)), annotate_fields=True)


def scope_map(tree: ast.Module) -> list[tuple[int, int, ast.AST]]:
    """(start, end, node) for every def/class, innermost last when sorted by width."""
    spans = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            end = getattr(node, "end_lineno", None)
            if end:
                spans.append((node.lineno, end, node))
    spans.sort(key=lambda t: t[1] - t[0])
    return spans


def collect(src: str):
    """Comment tokens as (lineno, col, text, verdict)."""
    out = []
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.COMMENT:
            out.append((tok.start[0], tok.start[1], tok.string, classify(tok.string)))
    return out


def _docstring_node(node):
    body = getattr(node, "body", [])
    if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)):
        return body[0]
    return None


def process(path: Path, header: tuple[str, str], apply: bool) -> dict:
    src = path.read_text()
    try:
        before = ast_signature(src)
        tree = ast.parse(src)
    except SyntaxError as e:
        return {"file": str(path), "error": f"unparseable: {e}"}

    comments = collect(src)
    spans = scope_map(tree)
    lines = src.split("\n")

    lifted: dict[int, list[str]] = {}
    drop_lines: set[int] = set()
    edits: dict[int, str] = {}

    for lineno, col, text, verdict in comments:
        if verdict == "keep":
            continue
        line = lines[lineno - 1]
        code_before = line[:col].strip()
        if verdict == "lift":
            owner = 0
            for s, e, node in spans:
                if s <= lineno <= e:
                    owner = s
                    break
            lifted.setdefault(owner, []).append(text.lstrip("#").strip())
        if code_before:
            edits[lineno] = line[:col].rstrip()
        else:
            drop_lines.add(lineno)

    for ln, new in edits.items():
        lines[ln - 1] = new
    kept = [l for i, l in enumerate(lines, start=1) if i not in drop_lines]
    new_src = "\n".join(kept)

    try:
        tree2 = ast.parse(new_src)
    except SyntaxError as e:
        return {"file": str(path), "error": f"broke on comment removal: {e}"}

    if lifted:
        new_src = _inject(new_src, tree2, lifted, src, spans)
        try:
            ast.parse(new_src)
        except SyntaxError as e:
            return {"file": str(path), "error": f"broke on docstring injection: {e}"}

    new_src = _add_header(new_src, header)

    try:
        after = ast_signature(new_src)
    except SyntaxError as e:
        return {"file": str(path), "error": f"broke on header: {e}"}
    if before != after:
        return {"file": str(path), "error": "AST CHANGED -- not written"}

    if apply:
        path.write_text(new_src if new_src.endswith("\n") else new_src + "\n")
    return {"file": str(path), "n_comments": len(comments),
            "n_lifted": sum(len(v) for v in lifted.values()),
            "n_dropped": len(drop_lines) + len(edits) - sum(len(v) for v in lifted.values()),
            "lifted": {k: v for k, v in lifted.items()}}


def _fmt_notes(texts: list[str], indent: str) -> list[str]:
    """Render lifted comments as a Notes block, safe to paste into a docstring.

    Backslashes are doubled. Several of these comments discuss LaTeX macros by name, and a
    literal \\N in a non-raw docstring is a unicode escape -- injecting one unescaped is a
    SyntaxError, which is how two of the analysis scripts failed this pass.
    """
    out = [f"{indent}", f"{indent}Notes:"]
    texts = [x.replace("\\", "\\\\") for x in texts]
    for t in texts:
        first = True
        for chunk in _wrap(t, 86 - len(indent) - 4):
            out.append(f"{indent}    {'- ' if first else '  '}{chunk}")
            first = False
    return out


def _wrap(text: str, width: int) -> list[str]:
    words, line, out = text.split(), "", []
    for w in words:
        if line and len(line) + 1 + len(w) > width:
            out.append(line); line = w
        else:
            line = f"{line} {w}".strip()
    if line:
        out.append(line)
    return out or [""]


def _inject(src: str, tree: ast.Module, lifted: dict[int, list[str]],
            orig_src: str, orig_spans) -> str:
    """Append Notes: blocks to the docstrings of the scopes that owned lifted comments.
    
    Notes:
        - docstring. Appending after this line put them in the module body, where
        - `Notes:` is a syntax error -- which is what the AST check caught.
    """
    lines = src.split("\n")
    name_of = {}
    for s, e, node in orig_spans:
        name_of.setdefault(s, node.name)

    targets = []
    for owner, texts in lifted.items():
        if owner == 0:
            node = tree
        else:
            node = next((n for n in ast.walk(tree)
                         if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                                           ast.ClassDef))
                         and n.name == name_of.get(owner)), None)
            if node is None:
                node = tree
        targets.append((node, texts))

    before: dict[int, list[str]] = {}
    after: dict[int, list[str]] = {}

    for node, texts in targets:
        ds = _docstring_node(node)
        if ds is not None:
            end = ds.end_lineno
            closing = lines[end - 1]
            indent = " " * (len(closing) - len(closing.lstrip()))
            if closing.strip() in ('"""', "'''"):
                before.setdefault(end - 1, []).extend(_fmt_notes(texts, indent))
            else:
                q = '"""' if '"""' in closing else "'''"
                lines[end - 1] = closing[:closing.rindex(q)].rstrip()
                after.setdefault(end - 1, []).extend(
                    _fmt_notes(texts, indent) + [f"{indent}{q}"])
        elif isinstance(node, ast.Module):
            first = node.body[0].lineno if node.body else 1
            block = ['"""Module notes.'] + _fmt_notes(texts, "") + ['"""', ""]
            before.setdefault(first - 1, []).extend(block)
        else:
            first = node.body[0].lineno
            base = lines[first - 1]
            indent = " " * (len(base) - len(base.lstrip()))
            block = ([f'{indent}"""{node.name}.']
                     + _fmt_notes(texts, indent) + [f'{indent}"""'])
            before.setdefault(first - 1, []).extend(block)

    out = []
    for i, line in enumerate(lines):
        out.extend(before.get(i, []))
        out.append(line)
        out.extend(after.get(i, []))
    return "\n".join(out)


def _add_header(src: str, header: tuple[str, str]) -> str:
    lines = src.split("\n")
    i = 0
    while i < len(lines) and (SHEBANG.match(lines[i]) or CODING.search(lines[i] or "")):
        i += 1
    block = [f"# {header[0]}", f"# {header[1]}", "#", "# Author: Raj", "# License: MIT"]
    return "\n".join(lines[:i] + block + lines[i:])


def derive_header(path: Path) -> tuple[str, str]:
    """First docstring line as the summary; a generic second line to be hand-corrected."""
    try:
        tree = ast.parse(path.read_text())
        doc = ast.get_docstring(tree) or ""
    except SyntaxError:
        doc = ""
    first = (doc.strip().split("\n")[0].strip() if doc else "").rstrip(".")
    if not first:
        first = path.stem.replace("_", " ").strip()
    second = "TODO: key input -> key output, or the method implemented."
    for line in doc.split("\n")[1:]:
        s = line.strip()
        if s.lower().startswith(("reads ", "writes ", "input", "output", "no new")):
            second = s.rstrip(".")
            break
    return first[:96], second[:96]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    files = []
    for p in args.paths:
        p = Path(p)
        files.extend(sorted(p.rglob("*.py")) if p.is_dir() else [p])

    results, failed = [], []
    for f in files:
        if f.name == "__init__.py" and not f.read_text().strip():
            continue
        r = process(f, derive_header(f), args.apply)
        results.append(r)
        if r.get("error"):
            failed.append(r)
            print(f"  !! {f}: {r['error']}")
        else:
            print(f"  {f.name:38s} comments={r['n_comments']:3d} "
                  f"lifted={r['n_lifted']:3d} dropped={r['n_dropped']:3d}")

    tot = sum(r.get("n_comments", 0) for r in results)
    lift = sum(r.get("n_lifted", 0) for r in results)
    print(f"\n{len(results)} files, {tot} comments, {lift} lifted, {len(failed)} failed")
    if args.report:
        import json
        Path(args.report).write_text(json.dumps(results, indent=2))
        print(f"report -> {args.report}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
