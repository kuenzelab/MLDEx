#!/usr/bin/env python3
# MLDEx - Abort-preconditions for the GB1 arm. Exits non-zero so the job never starts dirty
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Abort-preconditions for the GB1 arm. Exits non-zero so the job never starts dirty.

Three things can silently invalidate this run, and each is checked here rather than
discovered afterwards in the numbers.

1. THE WRONG FILE. GB1.csv is a DERIVED file: ProteinGym ships DMS_score, and this study
   adds Norm_Score_1 (min-max) and a constant Protein_Sequence column. So there are three
   distinct checksums in play and only one of them belongs on the staged input --

       archive   DMS_ProteinGym_substitutions.zip  ca1a4d46941ef33cc972245347118c7d
       extracted SPG1_STRSG_Wu_2016.csv            f4836be4042578170e3c16fda68710c3
       derived   GB1.csv          <-- gate on this  ef8e5dda35293f3d0fa9578dd03b394a

   Gating the staged CSV on the archive's md5 would abort every job; gating on nothing
   would let a truncated scp through. The first two are recorded as provenance.

2. THE ENVIRONMENT MOVED THE DRAW. Starting sets are drawn by rng.choice over the library's
   row order. That order is stable here, but the study has already been bitten once by a
   sort whose tie-break was not portable across builds. If the same (library, n_start, seed)
   produces a different start_digest on Barnard than it did on the workstation, the draw
   moved and no GB1 number is comparable to the pilot. That is a stop condition, not a
   warning.

3. VERSION DRIFT. numpy/scipy/sklearn/BLAS are recorded into the log so a future
   discrepancy can be attributed rather than guessed at.

Usage:  python -m mldex.hpc.gb1_preflight   # exit 0 = safe to run
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)

CSV = os.path.join(REPO, "Data", "Protein_Gym_Datasets", "GB1.csv")
REF = os.path.join(os.path.dirname(__file__), "gb1_reference.json")

PROVENANCE = {
    "proteingym_version": "1.3",
    "zenodo_doi": "10.5281/zenodo.15293562",
    "zenodo_published": "2025-04-27",
    "archive_md5": "ca1a4d46941ef33cc972245347118c7d",
    "extracted_csv_md5": "f4836be4042578170e3c16fda68710c3",
    "assay": "SPG1_STRSG_Wu_2016",
}


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def versions() -> dict:
    import numpy, scipy, sklearn
    out = {"python": sys.version.split()[0], "numpy": numpy.__version__,
           "scipy": scipy.__version__, "sklearn": sklearn.__version__}
    try:
        out["blas"] = json.dumps([{k: c.get(k) for k in ("internal_api", "version",
                                                         "num_threads", "filepath")}
                                  for c in numpy.show_config(mode="dicts")
                                  .get("Build Dependencies", {}).get("blas", [{}])])
    except Exception:
        try:
            import threadpoolctl
            out["blas"] = json.dumps([{k: c.get(k) for k in ("internal_api", "version",
                                                             "num_threads")}
                                      for c in threadpoolctl.threadpool_info()])
        except Exception as e:
            out["blas"] = f"unavailable: {type(e).__name__}"
    return out


def main() -> int:
    """main.
    
    Notes:
        - --- 1. the staged input is byte-identical to the one the pilot used
          --------------
        - --- 2. the starting draw is the same one the pilot made
          -------------------------
    """
    fail = []
    ref = json.load(open(REF)) if os.path.exists(REF) else {}

    print("[preflight] provenance")
    for k, v in PROVENANCE.items():
        print(f"    {k:22s} {v}")

    print("[preflight] environment")
    for k, v in versions().items():
        print(f"    {k:22s} {v}")

    if not os.path.exists(CSV):
        fail.append(f"GB1.csv missing at {CSV}")
    else:
        got, want = md5(CSV), ref.get("gb1_csv_md5")
        print(f"[preflight] GB1.csv md5 {got}  expected {want}")
        if want and got != want:
            fail.append(f"GB1.csv md5 {got} != expected {want} "
                        "(truncated transfer, or a different derivation)")

    if not fail and ref.get("pilot_cells"):
        from mldex.simulation.data import encode_cached
        from mldex.simulation.mlde import MLDEConfig, run_mlde
        _, X, y, ddg = encode_cached("GB1", ref["pilot_embedding"], verbose=False)
        for cell in ref["pilot_cells"]:
            r = run_mlde(X, y, ddg, MLDEConfig(
                n_start=cell["n_start"], n_gain=cell["n_gain"], seed=cell["seed"],
                acquisition="greedy", model=cell["model"], start="uniform",
                delta_excl=999.0, hpo_every=5))
            ok = r["start_digest"] == cell["start_digest"]
            print(f"[preflight] pilot {cell['model']:5s} n_gain={cell['n_gain']:3d} "
                  f"digest={r['start_digest']} {'MATCH' if ok else 'MISMATCH'} "
                  f"(expected {cell['start_digest']})")
            if not ok:
                fail.append(f"start digest moved for {cell}: the environment changed the "
                            "draw; GB1 results would not be comparable to the pilot")
            if abs(r["n_library"] - ref["n_library"]) > 0:
                fail.append(f"library size {r['n_library']} != {ref['n_library']} "
                            "(the filter is not behaving as unfiltered)")

    if fail:
        print("\n[preflight] ABORT")
        for f in fail:
            print(f"    !! {f}")
        return 1
    print("\n[preflight] OK — safe to run")
    return 0


if __name__ == "__main__":
    sys.exit(main())
