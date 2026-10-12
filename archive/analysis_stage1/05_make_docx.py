#!/usr/bin/env python3
# MLDEx - Stage 5 - Word versions of the manuscript and supplement
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Stage 5 - Word versions of the manuscript and supplement.

Briefings in Bioinformatics accepts free-format submission but asks for Word or RTF, and
wants the manuscript double-spaced and line-numbered. Pandoc will not honour the OUP
class, so the .docx is built from the same .tex source and then post-processed at the
OOXML level to add double spacing and continuous line numbers - neither of which pandoc
exposes as an option.

Outputs
-------
paper/main.docx
supplementary/supplementary.docx
preprint/preprint.docx
preprint/preprint_SI.docx
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "manuscript" / "paper"
SUPP = ROOT / "manuscript" / "supplementary"
PRE = ROOT / "manuscript" / "preprint"
CSL = PAPER / "csl" / "vancouver.csl"

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def run_pandoc(tex: Path, out: Path, bib: Path | None, resource_dir: Path,
               extra_paths: tuple[Path, ...] = ()) -> None:
    """run_pandoc.
    
    Notes:
        - does not evaluate, so the figure directory has to be handed to it explicitly.
    """
    paths = [resource_dir, resource_dir / "figures", *extra_paths]
    cmd = ["pandoc", str(tex), "-o", str(out),
           "--resource-path=" + ":".join(str(p) for p in paths),
           "--dpi=600"]
    if bib and bib.exists():
        cmd += ["--bibliography", str(bib), "--citeproc",
                "-M", "reference-section-title=References"]
        if CSL.exists():
            cmd += ["--csl", str(CSL)]
        else:
            print("  !! vancouver.csl missing; pandoc's default style will be used")
    subprocess.run(cmd, check=True, cwd=resource_dir)
    print(f"  pandoc -> {out.relative_to(ROOT)}")


def double_space_and_number(path: Path) -> None:
    """Inject double line spacing and continuous line numbering into a .docx.

    Pandoc has no switch for either. Both live in OOXML: paragraph spacing in the
    default paragraph style of styles.xml, line numbering in the section properties of
    document.xml.
    
    Notes:
        - 480 twentieths of a point = 24 pt = double spacing at 12 pt
    """
    tmp = path.with_suffix(".tmp.docx")
    with zipfile.ZipFile(path) as zin, \
            zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)

            if item.filename == "word/styles.xml":
                x = data.decode("utf-8")
                spacing = ('<w:spacing w:line="480" w:lineRule="auto" '
                           'w:before="0" w:after="160"/>')
                m = re.search(r'(<w:docDefaults>.*?<w:pPrDefault>\s*<w:pPr>)', x, re.S)
                if m:
                    x = x[:m.end()] + spacing + x[m.end():]
                elif "<w:pPrDefault/>" in x:
                    x = x.replace("<w:pPrDefault/>",
                                  f"<w:pPrDefault><w:pPr>{spacing}</w:pPr></w:pPrDefault>")
                data = x.encode("utf-8")

            elif item.filename == "word/document.xml":
                x = data.decode("utf-8")
                lnum = '<w:lnNumType w:countBy="1" w:start="1" w:restart="continuous"/>'
                if "<w:lnNumType" not in x:
                    x = re.sub(r'(<w:sectPr[^>]*>)', r'\1' + lnum, x, count=1)
                data = x.encode("utf-8")

            zout.writestr(item, data)
    shutil.move(tmp, path)
    print(f"  double-spaced + line-numbered {path.relative_to(ROOT)}")


def main() -> int:
    """main.
    
    Notes:
        - the preprint \\inputs ../shared/*, so pandoc must be able to follow that path
        - The SI build of the preprint is the same .tex with \\SIBUILD defined. Pandoc
          has no
        - equivalent switch, so the shared SI body is converted directly; the wrapper
          carries
    """
    if shutil.which("pandoc") is None:
        print("pandoc not found on PATH")
        return 1

    print("main.docx")
    run_pandoc(PAPER / "main.tex", PAPER / "main.docx", PAPER / "main.bib", PAPER)
    double_space_and_number(PAPER / "main.docx")

    print("preprint.docx")
    run_pandoc(PRE / "preprint.tex", PRE / "preprint.docx", PRE / "main.bib", PRE,
               extra_paths=(PAPER / "figures", PAPER))
    double_space_and_number(PRE / "preprint.docx")

    print("preprint_SI.docx")
    si_tex = ROOT / "manuscript" / "supplementary" / "supplementary.tex"
    run_pandoc(si_tex, PRE / "preprint_SI.docx", None,
               ROOT / "manuscript" / "supplementary")
    double_space_and_number(PRE / "preprint_SI.docx")

    print("supplementary.docx")
    run_pandoc(SUPP / "supplementary.tex", SUPP / "supplementary.docx", None, SUPP)
    double_space_and_number(SUPP / "supplementary.docx")

    for p in (PAPER / "main.docx", PRE / "preprint.docx",
              PRE / "preprint_SI.docx",
              SUPP / "supplementary.docx"):
        with zipfile.ZipFile(p) as z:
            imgs = [n for n in z.namelist() if n.startswith("word/media/")]
            doc = z.read("word/document.xml").decode()
        print(f"  {p.name}: {len(imgs)} embedded images, "
              f"{len(doc):,} chars, "
              f"line numbering={'yes' if '<w:lnNumType' in doc else 'NO'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
