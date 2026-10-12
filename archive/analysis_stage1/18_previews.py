#!/usr/bin/env python3
# MLDEx - Mirror every figure into results/previews/ as a single PNG gallery
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Mirror every figure into results/previews/ as a single PNG gallery.

The figure PDFs live next to the documents that include them: main-text figures under
manuscript/paper/figures/, supplementary ones under manuscript/supplementary/figures/,
and the ESMC figures alongside the main set. That is right for the build and wrong for
looking at them, so this collects all of them in one place at screen resolution.

Names are prefixed by where the figure is used, so the gallery sorts into reading order:
    main_NN_<stem>.png   figure NN of the manuscript, in the order the text cites them
    si_NN_<stem>.png     supplementary figure NN
    esmc_<stem>.png      the ESMC figures, not currently in either document

Run:  python3 analysis/18_previews.py        (or: make -C analysis previews)
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

OUT = S.ROOT / "results" / "previews"
PAPER_FIGS = S.ROOT / "manuscript" / "paper" / "figures"
SI_FIGS = S.ROOT / "manuscript" / "supplementary" / "figures"
MAIN_TEX = S.ROOT / "manuscript" / "shared" / "body.tex"
SI_TEX = S.ROOT / "manuscript" / "shared" / "si_body.tex"
DPI = 150


def cited_order(tex: Path) -> list[str]:
    """Figure file stems in the order the document includes them."""
    if not tex.exists():
        return []
    return re.findall(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", tex.read_text())


def render(pdf: Path, dest: Path) -> bool:
    if not pdf.exists():
        return False
    r = subprocess.run(
        ["pdftoppm", "-png", "-r", str(DPI), "-singlefile", str(pdf),
         str(dest.with_suffix(""))],
        capture_output=True)
    return r.returncode == 0


def main() -> int:
    """main.
    
    Notes:
        - figures that exist but no document cites yet -- the ESMC pair lives here
    """
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.png"):
        old.unlink()

    n = 0
    written: set[str] = set()

    for tag, tex, figdir in (("main", MAIN_TEX, PAPER_FIGS),
                             ("si", SI_TEX, SI_FIGS)):
        for i, name in enumerate(cited_order(tex), start=1):
            pdf = figdir / name
            stem = Path(name).stem
            dest = OUT / f"{tag}_{i:02d}_{stem}.png"
            if render(pdf, dest):
                written.add(stem)
                n += 1
                print(f"  {dest.name}")
            else:
                print(f"  !! missing {pdf.relative_to(S.ROOT)}")

    for pdf in sorted(PAPER_FIGS.glob("*.pdf")) + sorted(SI_FIGS.glob("*.pdf")):
        if pdf.stem in written:
            continue
        dest = OUT / f"uncited_{pdf.stem}.png"
        if render(pdf, dest):
            written.add(pdf.stem)
            n += 1
            print(f"  {dest.name}   (not cited by any document)")

    print(f"\n{n} figures -> {OUT.relative_to(S.ROOT)}/ at {DPI} dpi")
    return 0


if __name__ == "__main__":
    sys.exit(main())
