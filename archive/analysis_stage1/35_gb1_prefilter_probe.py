#!/usr/bin/env python3
# MLDEx - The stability prefilter's failure mode, demonstrated on a library it would destroy
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""The stability prefilter's failure mode, demonstrated on a library it would destroy.

This study's campaigns are run on libraries prefiltered at ddG <= 0.5 kcal/mol, and it
already reports that the filter is defined on a sparsely populated column: between 0.2% and
25% of rows in the four benchmark libraries carry a computed value, and a missing value is
stored as 0.0, which passes the test. That is a coverage argument. What it lacks is a case
where the filter is not merely uninformative but actively wrong, and GB1 supplies one.

GB1 (SPG1_STRSG_Wu_2016) varies four positions of protein G's B1 domain: V39, D40, G41 and
V54 in 1PGA numbering. Position 41 is a glycine in a tight turn, adopting backbone dihedrals
no other residue can. A fixed-backbone ddG calculator cannot relax that backbone, so every
substitution there registers as a steric catastrophe. EvoEF2 on the repaired 1PGA structure
assigns the 19 substitutions at position 41 a minimum of +22.73 kcal/mol -- not one is
tolerated -- against a median of +1.40 at position 40.

The consequence is not a noisy filter. 94.8% of the library mutates position 41, thousands of
those variants are experimentally at or above wild-type activity, and the single variant that
clears this study's success threshold is among them. A ddG <= 0.5 filter built on these
values would therefore admit a library in which success is unreachable by construction, and
nothing downstream would report anything unusual: the filtered library is still large, the
campaigns still run, they simply never succeed.

The point is not that EvoEF2 is a poor predictor. It is that a stability prefilter is a
structural assumption about which substitutions are viable, that assumption fails hardest
exactly where a landscape is most interesting, and a benchmark that applies one without
auditing it per library can silently make a library unwinnable.

Inputs are artifacts, not a live tool. The EvoEF2 values are checked in at
analysis/probe_data/gb1_singles_evoef2.csv, produced by:

    EvoEF2 --command=RepairStructure  --pdb=1pga.pdb
    EvoEF2 --command=BuildMutant      --pdb=gb1_Repair.pdb --mutant_file=singles.txt
    EvoEF2 --command=ComputeStability --pdb=gb1_Repair_Model_NNNN.pdb
    ddG = E(mutant) - E(wild type),  E(wild type) = -255.16

with EvoEF2 built from github.com/tommyhuangthu/EvoEF2 and 1PGA from the RCSB.

No new simulation. Reads the checked-in probe and the GB1 library.

Notes:
    - the study's prefilter threshold
    - the study's success threshold, as a fraction of library max
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

T = S.TABLES
DDG_CUT = 0.5
TARGET_FRAC = 0.95
G41 = 267


def main() -> None:
    """main.
    
    Notes:
        - the survivors, if the filter were applied additively over a variant's
          mutations
    """
    probe = pd.read_csv(Path(__file__).resolve().parent / "probe_data"
                        / "gb1_singles_evoef2.csv")
    lib = pd.read_csv(S.ROOT / "Data" / "Protein_Gym_Datasets" / "GB1.csv",
                      usecols=["mutant", "DMS_score", "Norm_Score_1"])

    print("[1] fixed-backbone ddG by mutated position (kcal/mol)")
    by = (probe.groupby(["pos_1pga", "wt_aa", "pos_proteingym"])["ddg_kcal_mol"]
          .agg(n="count", min="min", median="median", max="max").reset_index())
    by["n_tolerated"] = [int((probe[probe.pos_1pga == p]["ddg_kcal_mol"] <= DDG_CUT).sum())
                         for p in by["pos_1pga"]]
    for r in by.itertuples():
        print(f"  {r.wt_aa}{r.pos_1pga:<3d} n={r.n:2d}  min={r.min:+8.2f}  "
              f"median={r.median:+8.2f}  max={r.max:+8.2f}  "
              f"tolerated at <= {DDG_CUT}: {r.n_tolerated}")

    print("\n[2] what that filter would do to the library")
    hits = lib["mutant"].str.contains(f"[A-Z]{G41}[A-Z]", regex=True)
    n_target = TARGET_FRAC * lib["Norm_Score_1"].max()
    clears = lib["Norm_Score_1"] >= n_target
    wt_or_better = lib["DMS_score"] >= 1.0
    stats = {
        "n_variants": int(len(lib)),
        "n_hits_g41": int(hits.sum()),
        "pct_hits_g41": round(100 * float(hits.mean()), 1),
        "n_wt_or_better_g41": int((hits & wt_or_better).sum()),
        "n_target_clearing": int(clears.sum()),
        "n_target_clearing_g41": int((clears & hits).sum()),
        "pct_targets_deleted": round(100 * float((clears & hits).sum())
                                     / max(int(clears.sum()), 1), 0),
        "g41_min_ddg": round(float(probe[probe.pos_1pga == 41]["ddg_kcal_mol"].min()), 2),
        "g41_median_ddg": round(float(probe[probe.pos_1pga == 41]["ddg_kcal_mol"].median()), 1),
        "g41_max_ddg": round(float(probe[probe.pos_1pga == 41]["ddg_kcal_mol"].max()), 0),
        "pos40_median_ddg": round(float(probe[probe.pos_1pga == 40]["ddg_kcal_mol"].median()), 2),
        "n_tolerated_g41": int((probe[probe.pos_1pga == 41]["ddg_kcal_mol"] <= DDG_CUT).sum()),
        "ddg_cut": DDG_CUT,
    }
    for k, v in stats.items():
        print(f"  {k:26s} {v}")

    per_mut = dict(zip(probe["pos_proteingym"].astype(str) + probe["mut_aa"],
                       probe["ddg_kcal_mol"]))

    def additive(m: str) -> float:
        tot = 0.0
        for tok in m.split(":"):
            tot += per_mut.get(tok[1:], np.nan)
        return tot

    samp = lib.sample(min(20000, len(lib)), random_state=0)
    add = samp["mutant"].map(additive)
    stats["pct_pass_additive"] = round(100 * float((add <= DDG_CUT).mean()), 2)
    print(f"  {'pct_pass_additive':26s} {stats['pct_pass_additive']} "
          f"(over a {len(samp):,}-variant sample)")

    by.to_csv(T / "gb1_prefilter_by_position.csv", index=False)
    (T / "gb1_prefilter_summary.json").write_text(json.dumps(stats, indent=2,
                                                            sort_keys=True))
    print(f"\nwrote 1 table + gb1_prefilter_summary.json ({len(stats)} values)")


if __name__ == "__main__":
    main()
