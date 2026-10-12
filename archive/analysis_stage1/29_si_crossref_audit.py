#!/usr/bin/env python3
# MLDEx - Part D --- every supplementary item must be cited at least once in the main text
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Part D --- every supplementary item must be cited at least once in the main text.

An uncited supplementary table is one a reader has no route to. The supplement has grown
to a size where this cannot be checked by eye, so it is checked here: labels are read in
document order from si_body.tex, converted to the S-numbers LaTeX will assign them, and
searched for in the main text. Both citation forms are accepted --- the literal
"Supplementary Table~S12" the house style uses, and a \\ref to the label.

Output is the list of uncited items, which is the work list.
"""
from __future__ import annotations
import re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SI = (ROOT / "manuscript" / "shared" / "si_body.tex").read_text()
BODY = (ROOT / "manuscript" / "shared" / "body.tex").read_text()

def numbered(kind: str) -> list[tuple[str, str]]:
    """(S-number, label) in document order for tables or figures."""
    env = r"\\begin\{" + kind + r"\*?\}"
    out, n = [], 0
    for m in re.finditer(env + r"(.*?)" + r"\\end\{" + kind + r"\*?\}", SI, re.S):
        n += 1
        lab = re.search(r"\\label\{([^}]*)\}", m.group(1))
        out.append((f"S{n}", lab.group(1) if lab else "(no label)"))
    return out

def cited(kind_word: str, num: str, label: str) -> bool:
    pats = [rf"Supplementary\s+{kind_word}s?~?\\?s?{num}\b",
            rf"{kind_word}s?~{num}\b",
            rf"\\ref\{{{re.escape(label)}\}}"]
    return any(re.search(p, BODY) for p in pats)

fail = 0
for kind, word in (("table", "Table"), ("figure", "Figure")):
    items = numbered(kind)
    miss = [(n, l) for n, l in items if not cited(word, n, l)]
    print(f"\n{word}s in the supplement: {len(items)};  uncited: {len(miss)}")
    for n, l in miss:
        print(f"  UNCITED  {word} {n:4s}  {l}")
    fail += len(miss)

notes = re.findall(r"\\subsection\*\{Note (S\d+)", SI)
miss_n = [n for n in notes if not re.search(rf"Note~?{n}\b", BODY)]
print(f"\nNotes: {len(notes)};  uncited: {len(miss_n)} {miss_n}")
fail += len(miss_n)
print(f"\n{fail} uncited item(s)")
sys.exit(0)
