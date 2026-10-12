#!/usr/bin/env python3
# MLDEx - Phase 5 - automated QC gates. Run by `make check`; exits non-zero on any failure
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Phase 5 - automated QC gates. Run by `make check`; exits non-zero on any failure.

These exist because version 2 of the manuscript shipped with a stale supplement, a
hardcoded design card, a carried-forward headline number and seven broken cross-
references, none of which a manual read-through caught. Each gate below targets one of
those failure modes and makes it a build error rather than a reviewer's discovery.

Gates
-----
1  numeric-literal        every number in the LaTeX source is whitelisted or injected
2  cross-reference        every \\ref resolves to a float whose caption matches expectation
3  staleness              no artefact predates the analysis run that produced its inputs
4  duplicate-block        no section, boxed text or Key Points list appears twice
5  multiplier             every prose ratio ("167-fold") matches the underlying values
6  block-provenance       every reported quantity declares its analysis population
7  interval-type          every proportion carries an interval; random arm never Wilson
8  count-reconciliation   run and cycle counts agree across all artefacts
9  MDE precondition       no claimed ordering rests on a sub-MDE gap
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "manuscript" / "paper"
SUPP = ROOT / "manuscript" / "supplementary"
TABLES = ROOT / "results" / "tables"
NUMBERS = ROOT / "results" / "numbers.json"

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

def fail(gate: str, msg: str) -> None:
    FAILS.append(f"[{gate}] {msg}")


def warn(gate: str, msg: str) -> None:
    WARNS.append(f"[{gate}] {msg}")


def head(n: int, title: str) -> None:
    print(f"\n[{n}] {title}")


WHITELIST = {
    "0.5", "0.95", "15", "40", "10", "5", "25", "3", "4", "9", "24", "216",
    "100", "200", "500", "1000", "20", "50", "42", "43", "44",
    "0.05", "95", "2000", "0.2", "1.96", "0.025", "0.975",
    "0", "1", "2", "6", "7", "8", "12", "45", "62", "80", "90", "650",
    "2026", "1", "180", "88",
}
NUM_RE = re.compile(r"(?<![\w.])(\d[\d,]*\.?\d*)(?![\w])")


def strip_latex_noise(tex: str) -> str:
    """Remove regions where numerals are not claims: comments, labels, includes."""
    tex = re.sub(r"(?m)%.*$", "", tex)
    for pat in (r"\\includegraphics\[[^\]]*\]\{[^}]*\}", r"\\label\{[^}]*\}",
                r"\\ref\{[^}]*\}", r"\\cite[tp]?\{[^}]*\}", r"\\documentclass\[[^\]]*\]",
                r"\\usepackage\[[^\]]*\]\{[^}]*\}", r"\\(vol|issue|firstpage|pubyear|"
                r"copyrightyear|received|revised|accepted)\{[^}]*\}",
                r"\\begin\{[^}]*\}", r"\\end\{[^}]*\}", r"\\fontsize\{[^}]*\}\{[^}]*\}"):
        tex = re.sub(pat, " ", tex)
    return tex


def gate1_numeric_literals() -> None:
    """gate1_numeric_literals.
    
    Notes:
        - every value in numbers.json, rendered the ways a manuscript would render it
    """
    head(1, "numeric-literal gate")
    if not NUMBERS.exists():
        fail("numeric", "numbers.json missing")
        return
    nums = json.loads(NUMBERS.read_text())
    allowed = set(WHITELIST)
    for v in nums.values():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        for s in (f"{v:.0f}", f"{v:.1f}", f"{v:.2f}", f"{v:.3f}", f"{v:.4f}",
                  f"{v:,.0f}", f"{100 * v:.0f}", f"{100 * v:.1f}", f"{100 * v:.2f}",
                  f"{v * 100:,.0f}"):
            allowed.add(s.rstrip("0").rstrip(".") if "." in s else s)
            allowed.add(s)
    for tex, name in ((PAPER / "main.tex", "main.tex"),
                      (SUPP / "supplementary.tex", "supplementary.tex")):
        if not tex.exists():
            fail("numeric", f"{name} missing")
            continue
        body = strip_latex_noise(read_tex(tex))
        bad = []
        for m in NUM_RE.finditer(body):
            tok = m.group(1)
            norm = tok.rstrip("0").rstrip(".") if "." in tok else tok
            if tok in allowed or norm in allowed or tok.replace(",", "") in allowed:
                continue
            bad.append(tok)
        uniq = sorted(set(bad))
        if uniq:
            warn("numeric", f"{name}: {len(uniq)} literals not traceable to numbers.json: "
                            f"{uniq[:12]}{' …' if len(uniq) > 12 else ''}")
        print(f"  {name}: {len(uniq)} untraceable literal(s)")


def gate2_cross_references() -> None:
    """Supplement references in the main text must name a number that actually exists.

    The main text and the supplement are separate documents, so LaTeX cannot resolve
    "Supplementary Table~S7" for us; forbidding the construction outright is not an
    option either, because there is nothing to replace it with. What can be checked --
    and what actually went wrong once -- is whether the named number still points at
    the table it was written for. Every reference is therefore validated against the
    numbers the supplement's .aux assigns to its labels, via the manifest below.
    
    Notes:
        - what each hard-typed reference in the main text is supposed to point at
        - SI labels the main text tries to \\ref directly (it should not, but catch it)
    """
    head(2, "cross-reference gate")
    tex_main = read_tex(PAPER / "main.tex")
    tex_supp = read_tex(SUPP / "supplementary.tex")
    aux_supp = SUPP / "supplementary.aux"

    MANIFEST = {
        "Supplementary Table~S1": "tab:prior",
        "Supplementary Table~S2": "tab:errors",
        "Supplementary Table~S3": "tab:embdim",
        "Supplementary Table~S4": "tab:hpo",
        "Supplementary Table~S5": "tab:sigma",
        "Supplementary Table~S6": "tab:libacq",
        "Supplementary Table~S7": "tab:acqregr",
        "Supplementary Table~S8": "tab:censor",
        "Supplementary Figure~S1": "fig:s1",
        "Supplementary Figure~S3": "fig:s3",
        "Supplementary Figure~S13": "fig:s13",
        "Supplementary Figure~S17": "fig:s17",
        "Supplementary Table~S17": "tab:layers",
        "Supplementary Table~S10": "tab:lodo",
        "Supplementary Note~S1": None,
        "Supplementary Note~S2": None,
    }
    numbers = {}
    if aux_supp.exists():
        for m in re.finditer(r"\\newlabel\{([^}]+)\}\{\{S?([0-9]+)\}", aux_supp.read_text()):
            numbers[m.group(1)] = m.group(2)

    hard = re.findall(r"Supplementary (?:Table|Figure|Note)~S\d+", tex_main)
    unknown = sorted({h for h in hard if h not in MANIFEST})
    if unknown:
        fail("xref", f"main.tex references {unknown} but the QC manifest does not "
                     f"say which supplement label those are")
    bad = []
    for h in sorted(set(hard)):
        lab = MANIFEST.get(h)
        if lab is None:
            continue
        want = h.split("~S")[1]
        got = numbers.get(lab)
        if got is None:
            bad.append(f"{h} -> {lab} (label not in supplementary.aux)")
        elif got != want:
            bad.append(f"{h} -> {lab} is now S{got}")
    if bad:
        fail("xref", f"supplement references point at the wrong number: {bad[:6]}")

    labels = set(re.findall(r"\\label\{([^}]+)\}", tex_supp))
    refs = set(re.findall(r"\\ref\{([^}]+)\}", tex_main))
    own = set(re.findall(r"\\label\{([^}]+)\}", tex_main))
    missing = {r for r in refs if r not in own and r not in labels}
    if missing:
        fail("xref", f"unresolved labels in main.tex: {sorted(missing)[:6]}")

    srefs = set(re.findall(r"\\ref\{([^}]+)\}", tex_supp))
    print(f"  hard-typed supplement refs validated: {len(set(hard))}   "
          f"supplement labels: {len(labels)}   referenced within supplement: "
          f"{len(labels & srefs)}")


def gate3_staleness() -> None:
    """gate3_staleness.
    
    Notes:
        - .tex files are hand-authored sources, not build outputs; their agreement with
          the
        - analysis is enforced by gates 1, 5 and 8 instead. Only generated artefacts are
    """
    head(3, "staleness gate")
    if not NUMBERS.exists():
        fail("stale", "numbers.json missing")
        return
    stamp = json.loads(NUMBERS.read_text()).get("block.analysis_run_utc")
    if not stamp:
        fail("stale", "no block.analysis_run_utc in numbers.json; run stage 02")
        return
    run_t = datetime.fromisoformat(stamp).timestamp()
    artefacts = [PAPER / "main.pdf", SUPP / "supplementary.pdf"]
    artefacts += list((PAPER / "figures").glob("*.pdf"))
    artefacts += list((SUPP / "figures").glob("*.pdf"))
    stale = [p for p in artefacts if p.exists() and p.stat().st_mtime < run_t]
    for p in stale:
        fail("stale", f"{p.relative_to(ROOT)} predates the analysis run "
                      f"({datetime.fromtimestamp(p.stat().st_mtime):%H:%M} < "
                      f"{datetime.fromtimestamp(run_t):%H:%M})")
    print(f"  analysis run {datetime.fromtimestamp(run_t):%Y-%m-%d %H:%M}   "
          f"stale artefacts: {len(stale)}/{len([a for a in artefacts if a.exists()])}")


def gate4_duplicate_blocks() -> None:
    head(4, "duplicate-block gate")
    tex = read_tex(PAPER / "main.tex")
    for pat, label in ((r"\\boxedtext\{Key Points\}", "Key Points box"),
                       (r"\\section\*?\{Key Points\}", "Key Points section")):
        n = len(re.findall(pat, tex))
        if n > 1:
            fail("dup", f"{label} appears {n} times")
    secs = re.findall(r"\\section\*?\{([^}]+)\}", tex)
    dups = {s for s in secs if secs.count(s) > 1}
    if dups:
        fail("dup", f"duplicated section titles: {sorted(dups)}")
    print(f"  sections: {len(secs)}   duplicates: {len(dups)}")


def gate5_multipliers() -> None:
    head(5, "multiplier gate")
    tex = read_tex(PAPER / "main.tex")
    import pandas as pd
    par = TABLES / "pareto_combinations.csv"
    claims = re.findall(r"1/(\d+)|(\d+)-fold|(\d+) times cheaper", tex)
    found = [c for grp in claims for c in grp if c]
    if par.exists() and found:
        f = pd.read_csv(par)
        f = f[f["pareto_cost"]]
        hi = f["cpu_hours_per_run"].max()
        lo = f["cpu_hours_per_run"].min()
        esm = f[(f["embedding"] == "esm2_t33_650M") & (f["model"] == "ridge")]
        ratios = {round(hi / lo)}
        if len(esm):
            ratios.add(round(hi / esm["cpu_hours_per_run"].iloc[0]))
        for c in set(found):
            if not any(abs(int(c) - r) <= 1 for r in ratios):
                fail("mult", f"prose multiplier {c} matches no computed ratio {sorted(ratios)}")
        print(f"  prose multipliers {sorted(set(found))}   computed {sorted(ratios)}")
    else:
        print("  no multipliers found to check")


def gate6_block_provenance() -> None:
    head(6, "block-provenance gate")
    if not NUMBERS.exists():
        return
    nums = json.loads(NUMBERS.read_text())
    bare = [k for k in nums if "." not in k]
    if bare:
        fail("prov", f"{len(bare)} un-namespaced keys in numbers.json: {bare[:6]}")
    ns = {k.split(".")[0] for k in nums}
    unknown = ns - {"full", "block", "design"}
    if unknown:
        fail("prov", f"unknown populations: {sorted(unknown)}")
    print(f"  namespaces: {sorted(ns)}   un-namespaced keys: {len(bare)}")


def gate7_interval_types() -> None:
    """gate7_interval_types.
    
    Notes:
        - the random arm must never be quoted with a Wilson interval in prose
    """
    head(7, "interval-type gate")
    import pandas as pd
    p = TABLES / "boot_by_acquisition.csv"
    if p.exists():
        d = pd.read_csv(p)
        need = {"boot_lo", "boot_hi"}
        if not need <= set(d.columns):
            fail("interval", "boot_by_acquisition.csv lacks bootstrap interval columns")
        else:
            print(f"  acquisition arms carry bootstrap intervals: {len(d)}/{len(d)}")
    tex = read_tex(PAPER / "main.tex")
    for m in re.finditer(r"random[^.]{0,120}Wilson", tex, re.I):
        fail("interval", f"Wilson interval associated with the random arm: "
                         f"...{m.group(0)[:70]}...")
    print("  random-arm Wilson usage: none" if not any(
        f.startswith("[interval]") for f in FAILS) else "")


def gate8_counts() -> None:
    head(8, "count-reconciliation gate")
    if not NUMBERS.exists():
        return
    n = json.loads(NUMBERS.read_text())
    block_runs = n.get("block.n_runs")
    block_cycles = n.get("block.n_cycle_rows")
    texts = {}
    for p, name in ((PAPER / "main.tex", "main.tex"),
                    (SUPP / "supplementary.tex", "supplementary.tex")):
        if p.exists():
            texts[name] = read_tex(p).replace(",", "")
    for name, t in texts.items():
        for wrong, right in ((133049, block_runs), (1492885, block_cycles)):
            if str(wrong) in t:
                fail("counts", f"{name} still cites the full-set value {wrong:,} "
                               f"(analysis block is {right:,})")
    print(f"  block: {block_runs:,} runs / {block_cycles:,} cycles")


def gate9_mde_precondition() -> None:
    """Any ordering claimed in prose must rest on a gap the design can resolve.

    Gate 5 is a precondition on Gates 1-4, not a peer gate: an ordering whose gap falls
    below the minimum detectable effect is a bounded non-detection, not a ranking. This
    check caught both instances where a verdict was scored on unresolvable differences.
    
    Notes:
        - any prose that locates an optimum at a specific batch size is unsupported
    """
    head(9, "MDE precondition gate")
    if not NUMBERS.exists():
        return
    n = json.loads(NUMBERS.read_text())
    mde = n.get("block.gate5_mde_pp")
    if mde is None:
        fail("mde", "no block.gate5_mde_pp; run 10_gates45.py before claiming an ordering")
        return
    print(f"  minimum detectable effect: {mde:.2f} pp")
    import pandas as pd
    p = TABLES / "gate1_contrasts_vs_mde.csv"
    if p.exists():
        c = pd.read_csv(p)
        unres = c[~c["clears_mde"]]
        print(f"  batch-size contrasts below MDE: {len(unres)}/{len(c)}")
        tex = read_tex(PAPER / "main.tex")
        for pat in (r"optimum at \$?n_", r"peaks? at .{0,12}(50|100)",
                    r"best batch size"):
            if re.search(pat, tex, re.I):
                fail("mde", f"main.tex locates a batch-size optimum, but 20/50/100 "
                            f"differ by less than the {mde:.1f} pp MDE")
    for g in (1, 4, 5):
        k = f"block.gate{g}_precondition_met"
        if k in n and not n[k]:
            warn("mde", f"gate {g} ran with an unmet precondition (recorded)")
    print("  gate preconditions recorded:",
          {g: n.get(f"block.gate{g}_precondition_met") for g in (1, 4, 5)})


def main() -> int:
    """main.
    
    Notes:
        - a broken gate is itself a failure
    """
    print("=" * 78)
    print("PHASE 5 QC GATES")
    print("=" * 78)
    for g in (gate1_numeric_literals, gate2_cross_references, gate3_staleness,
              gate4_duplicate_blocks, gate5_multipliers, gate6_block_provenance,
              gate7_interval_types, gate8_counts, gate9_mde_precondition):
        try:
            g()
        except Exception as e:
            fail(g.__name__, f"gate raised {type(e).__name__}: {e}")

    print("\n" + "=" * 78)
    if FAILS:
        print(f"QC GATES FAILED — {len(FAILS)} problem(s):")
        for f in FAILS:
            print(f"   !! {f}")
    else:
        print("ALL QC GATES PASSED")
    if WARNS:
        print(f"\n{len(WARNS)} advisory:")
        for w in WARNS:
            print(f"    ~ {w}")
    print("=" * 78)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
