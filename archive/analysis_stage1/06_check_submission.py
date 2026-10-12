#!/usr/bin/env python3
# MLDEx - Stage 6 - submission checks
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Stage 6 - submission checks.

Verifies the mechanical properties a publisher checks first, and re-verifies every
headline number in the manuscript against the CSV it claims to come from. Exits non-zero
if any check fails, so `make check` is a real gate rather than a report.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "manuscript" / "paper"
SUPP = ROOT / "manuscript" / "supplementary"
PRE = ROOT / "manuscript" / "preprint"
TABLES = ROOT / "results" / "tables"

FAILS: list[str] = []
WARNS: list[str] = []



def read_tex(path: Path, _depth: int = 0) -> str:
    """Read a .tex file with every \\input expanded in place.

    main.tex and preprint.tex are thin wrappers around manuscript/shared/*.tex, so a gate
    that reads the wrapper alone sees none of the prose it is supposed to police. This
    resolves \\input relative to the including file, exactly as LaTeX does.
    """
    if not path.exists() or _depth > 8:
        return ""
    txt = path.read_text()

    def sub(m):
        """sub.
        
        Notes:
            - CSVs; they ARE the traceable source, so expanding them into the prose
              would make
        """
        rel = m.group(1).strip()
        if rel.rsplit("/", 1)[-1].startswith("numbers") or "tabfrag/" in rel:
            return ""
        cand = (path.parent / rel)
        for p in (cand, cand.with_suffix(".tex"), Path(str(cand) + ".tex")):
            if p.exists() and p.is_file():
                return read_tex(p, _depth + 1)
        return ""

    return re.sub(r"\\input\{([^}]+)\}", sub, txt)

def check(ok: bool, label: str, detail: str = "") -> None:
    print(f"  {'OK ' if ok else '!! '}{label}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(f"{label} {detail}".strip())


def warn(ok: bool, label: str, detail: str = "") -> None:
    print(f"  {'OK ' if ok else ' ~ '}{label}{('  ' + detail) if detail else ''}")
    if not ok:
        WARNS.append(f"{label} {detail}".strip())


def latex_log_checks() -> None:
    print("\n[1] LaTeX build")
    for name, log in (("main", PAPER / "main.log"), ("supplementary", SUPP / "supplementary.log")):
        if not log.exists():
            check(False, f"{name}.log present")
            continue
        t = log.read_text(errors="ignore")
        check(len(re.findall(r"^! ", t, re.M)) == 0, f"{name}: no LaTeX errors")
        check(len(re.findall(r"Citation .* undefined", t)) == 0,
              f"{name}: no undefined citations")
        check(len(re.findall(r"Reference .* undefined", t)) == 0,
              f"{name}: no undefined references")
        over = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9.]+)pt", t)]
        big = [x for x in over if x > 5]
        warn(not big, f"{name}: no overfull hbox > 5pt",
             f"({len(big)} boxes, worst {max(big):.1f}pt)" if big else "")


def pdf_checks() -> None:
    print("\n[2] PDFs")
    for name, pdf in (("main", PAPER / "main.pdf"),
                      ("preprint", PRE / "preprint.pdf"),
                      ("supplementary", SUPP / "supplementary.pdf")):
        check(pdf.exists(), f"{name}.pdf exists")
        if not pdf.exists():
            continue
        try:
            fonts = subprocess.run(["pdffonts", str(pdf)], capture_output=True,
                                   text=True, check=True).stdout
            rows = [r.split() for r in fonts.splitlines()[2:] if r.strip()]
            not_embedded = [r[0] for r in rows if len(r) > 4 and r[4] == "no"]
            check(not not_embedded, f"{name}: all fonts embedded",
                  ", ".join(not_embedded[:3]) if not_embedded else "")
        except Exception as e:
            warn(False, f"{name}: pdffonts unavailable", str(e))
        mb = pdf.stat().st_size / 1e6
        warn(mb < 20, f"{name}: file size sane", f"{mb:.1f} MB")


def figure_checks() -> None:
    print("\n[3] Figures")
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    bad_w, bad_h, missing_vec = [], [], []
    pngs = sorted((PAPER / "figures").glob("*.png")) + \
        sorted((SUPP / "figures").glob("*.png")) + [PAPER / "graphical_abstract.png"]
    for f in pngs:
        if not f.exists():
            continue
        w, h = Image.open(f).size
        if w / 600 * 25.4 > 181:
            bad_w.append((f.name, round(w / 600 * 25.4)))
        if h / 600 * 25.4 > 250:
            bad_h.append((f.name, round(h / 600 * 25.4)))
        if not f.with_suffix(".pdf").exists():
            missing_vec.append(f.name)
    check(not bad_w, "every figure within the 180 mm column width", str(bad_w[:3]))
    check(not bad_h, "every figure within the 250 mm page height", str(bad_h[:3]))
    check(not missing_vec, "every figure has a vector PDF", str(missing_vec[:3]))
    print(f"     {len(pngs)} figures checked at 600 dpi")

    used = set(re.findall(r"includegraphics\[[^\]]*\]\{([^}]+)\}",
                          read_tex(PAPER / "main.tex")))
    used |= set(re.findall(r"includegraphics\[[^\]]*\]\{([^}]+)\}",
                           read_tex(SUPP / "supplementary.tex")))
    missing = [u for u in used
               if not (PAPER / "figures" / u).exists()
               and not (SUPP / "figures" / u).exists()
               and not (PAPER / u).exists()]
    check(not missing, "every referenced figure file exists", str(missing[:3]))


def docx_checks() -> None:
    print("\n[4] Word versions")
    for name, d in (("main", PAPER / "main.docx"),
                    ("supplementary", SUPP / "supplementary.docx")):
        check(d.exists(), f"{name}.docx exists")
        if not d.exists():
            continue
        with zipfile.ZipFile(d) as z:
            doc = z.read("word/document.xml").decode()
            styles = z.read("word/styles.xml").decode()
            imgs = [n for n in z.namelist() if n.startswith("word/media/")]
        check("<w:lnNumType" in doc, f"{name}.docx: line numbering present")
        check('w:line="480"' in styles, f"{name}.docx: double spacing present")
        check(len(imgs) > 0, f"{name}.docx: figures embedded", f"{len(imgs)} images")


def number_checks() -> None:
    """Verify the injection layer, then recompute three headline values from the CSVs.

    Revision 3 replaced per-number "% SOURCE:" comments with a macro layer: the .tex
    sources contain \\Nfoo macros and numbers.tex is generated from numbers.json. The
    check that matters is therefore that every macro a document uses is defined, that
    numbers.tex is not older than numbers.json, and that a few values still reproduce
    when recomputed straight from the tables.
    
    Notes:
        - --- the preprint must be the same text, not a fork
          ---------------------------------
        - Briefings in Bioinformatics caps the abstract at 250 words. It was 718 before
          the
        - Part C pass and nothing in the build would have caught that, so it is checked
          here.
        - Each \\Nfoo macro is counted as one word, which is what it expands to in every
          case
        - used in the abstract (a number or a short phrase); the count is therefore a
          lower
        - bound only if a macro expands to several words, and none currently does.
        - The corpus handle embeds its own scale, so it silently goes stale when the run
          count
        - changes -- it read MLDEBench124k after the ESM-C and SLAE arms took the block
          to 145k.
        - Part D: an uncited supplementary item is one a reader has no route to. The
          supplement
        - is large enough that this cannot be eyeballed, so it is enforced.
        - the excluded stratum may be named only where the text says it is excluded
    """
    print("\n[5] Numbers in the manuscript vs the tables")
    import pandas as pd
    raw = json.loads((ROOT / "results" / "numbers.json").read_text())
    N = {k[len("block."):]: v for k, v in raw.items() if k.startswith("block.")}
    tex = read_tex(PAPER / "main.tex")
    stex = read_tex(SUPP / "supplementary.tex")

    for doc, src in (("main.tex", tex), ("supplementary.tex", stex),
                     ("preprint.tex", read_tex(PRE / "preprint.tex"))):
        nums = {"main.tex": PAPER, "supplementary.tex": SUPP,
                "preprint.tex": PRE}[doc] / "numbers.tex"
        defined = set(re.findall(r"\\newcommand\{\\(N[A-Za-z]+)\}", nums.read_text()))
        used = set(re.findall(r"\\(N[A-Za-z]+)", src))
        missing = sorted(used - defined)
        check(not missing, f"{doc}: every \\N macro is defined",
              f"undefined: {missing[:6]}" if missing else f"{len(used)} macros used")
        stale = nums.stat().st_mtime < (ROOT / "results" / "numbers.json").stat().st_mtime
        check(not stale, f"{doc}: numbers.tex not older than numbers.json",
              "re-run analysis/12_inject_numbers.py" if stale else "")

    body = (ROOT / "manuscript" / "shared" / "body.tex")
    for w, label in ((PAPER / "main.tex", "main.tex"), (PRE / "preprint.tex", "preprint.tex")):
        check("shared/body" in w.read_text(), f"{label} \\inputs the shared body",
              "the journal version and the preprint must not carry separate copies")
    import re as _re
    _abs = (ROOT / "manuscript" / "shared" / "abstract.tex").read_text()
    _abs = _re.sub(r"^%%.*$", "", _abs, flags=_re.M)
    _abs = _re.sub(r"\\N[A-Za-z]+", "X", _abs)
    _abs = _re.sub(r"\\[a-zA-Z]+", " ", _abs)
    _abs = _re.sub(r"[{}$\\-]", " ", _abs)
    _nw = len([w for w in _abs.split() if any(c.isalnum() for c in w)])
    check(_nw <= 250, "abstract within the 250-word limit", f"{_nw} words")

    _cn = _re.search(r"\\newcommand\{\\corpus\}\{([A-Za-z]+)(\d+)k\}",
                     (ROOT / "manuscript" / "shared" / "corpus.tex").read_text())
    _runs = int(str(N["n_runs"]).replace(",", ""))
    check(_cn is not None and int(_cn.group(2)) == round(_runs / 1000),
          "corpus name matches the run count",
          f"{_cn.group(0).split('{')[-1].rstrip('}') if _cn else '?'} vs {_runs:,} runs")

    import subprocess as _sp
    _au = _sp.run([sys.executable, str(Path(__file__).parent / "29_si_crossref_audit.py")],
                  capture_output=True, text=True).stdout
    _un = int(_re.search(r"(\d+) uncited item", _au).group(1))
    check(_un == 0, "every supplementary item is cited in the main text",
          f"{_un} uncited")

    check(body.exists() and body.stat().st_size > 20000, "shared/body.tex present")

    check(N["n_runs"] == 145148, "balanced block is 145,148 runs", f"{N['n_runs']:,}")
    check(N["n_cycle_rows"] == 1674288, "1,674,288 cycles", f"{N['n_cycle_rows']:,}")
    check(N["mcnemar_top15_n_significant"] == 0,
          "no top-15 McNemar comparison is significant")

    ctx = [m.start() for m in re.finditer(r"3000", tex)]
    ok3000 = all("excluded" in tex[max(0, i - 400):i + 400]
                 or "outside" in tex[max(0, i - 400):i + 400]
                 or "not reported" in tex[max(0, i - 400):i + 400] for i in ctx)
    check(ok3000, "n_start = 3000 appears only where it is declared excluded",
          f"{len(ctx)} mention(s)")

    cm = pd.read_csv(TABLES / "cost_by_model.csv").set_index("model")
    check(round(float(cm.loc["ridge", "successes_per_cpu_hour"]), 1) == 118.1,
          "ridge = 118.1 successes per CPU-hour")
    par = pd.read_csv(TABLES / "pareto_combinations.csv")
    f = par[par["pareto_cost"]]
    ratio = (f["cpu_hours_per_run"].max() / f.loc[f["embedding"].eq("esm2_t33_650M")
             & f["model"].eq("ridge"), "cpu_hours_per_run"].iloc[0])
    check(160 <= ratio <= 175, "cost ratio on the frontier is ~170-fold", f"{ratio:.1f}x")
    an = pd.read_csv(TABLES / "variance_decomposition_anova.csv").set_index("term")
    check(round(float(an.loc["embedding", "partial_eta_sq"]), 3) == 0.009,
          "representation partial eta^2 = 0.009")



def main() -> int:
    print("=" * 78)
    print("SUBMISSION CHECKS")
    print("=" * 78)
    latex_log_checks()
    pdf_checks()
    figure_checks()
    docx_checks()
    number_checks()

    print("\n" + "=" * 78)
    if FAILS:
        print(f"FAILED - {len(FAILS)} check(s):")
        for f in FAILS:
            print(f"   !! {f}")
    else:
        print("ALL CHECKS PASSED")
    if WARNS:
        print(f"\n{len(WARNS)} advisory warning(s):")
        for w in WARNS:
            print(f"    ~ {w}")
    print("=" * 78)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
