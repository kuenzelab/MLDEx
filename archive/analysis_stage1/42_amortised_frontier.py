#!/usr/bin/env python3
# MLDEx - F1. The cost--success frontier when feature generation is not free
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""F1. The cost--success frontier when feature generation is not free.

The reported frontier counts model-fitting time only. Four of the five ridge points on it use
protein-language-model features, and the cost of producing those features -- a forward pass
over every variant in the library -- is excluded. That is defensible under one amortisation
and indefensible under another, and the manuscript currently states neither.

Two conventions bracket the truth.

  per corpus     the encoding is produced once per (library, representation) and reused by
                 every run that shares it. This is what this study actually did, and it is
                 what a group running a large benchmark would do.
  per campaign   a practitioner running ONE campaign on ONE library pays the whole encoding
                 cost for that campaign. This is the cost that matters to the reader the
                 recommendation is aimed at.

Encoding time was not logged when the corpus was generated, so the frontier cannot simply be
recomputed. What is available is one measured encode: ESM-2 650M over GB1's 149,360 variants
at 448 residues took 12,570 s on an RTX 3070. Cost is taken to scale with the number of
residues processed, which is the dominant term for a transformer at fixed batch size, and the
per-library cost is obtained by scaling that measurement. The result is an order-of-magnitude
statement, and is reported as one: the question is not what the exact cost is but whether the
frontier's composition survives including it at all.

The descriptor encodings are excluded from this correction. They are seconds of CPU on the
same libraries -- site:georgiev over GB1 took 86 s -- so they are negligible under either
convention, which is itself part of the finding.

No new simulation. Reads pareto_combinations.csv and library_properties.csv.

Notes:
    - measured on this workstation: ESM-2 650M, 149,360 sequences of 448 residues, RTX
      3070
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
REF_SECONDS, REF_VARIANTS, REF_LEN = 12570.0, 149360, 448
REF_RESIDUES = REF_VARIANTS * REF_LEN
PLM_PREFIXES = ("esm", "prot_t5", "prost_t5", "ankh", "saprot", "prosst", "venus", "slae")


def is_plm(emb: str) -> bool:
    base = emb.split(":")[-1]
    return any(base.startswith(p) for p in PLM_PREFIXES)


def main() -> None:
    """main.
    
    Notes:
        - residues per library, and the encode cost implied by the reference measurement
        - per campaign: one run bears the encoding of the library it runs on
    """
    par = pd.read_csv(T / "pareto_combinations.csv")
    lp = pd.read_csv(T / "library_properties.csv").set_index("dataset")
    fr = par[par["pareto_cost"]].sort_values("cpu_hours_per_run").reset_index(drop=True)

    res = {ds: int(lp.loc[ds, "n_variants_filtered"]) * int(lp.loc[ds, "seq_len"])
           for ds in S.DATASETS}
    enc_h = {ds: REF_SECONDS * (res[ds] / REF_RESIDUES) / 3600 for ds in S.DATASETS}
    total_enc_h = sum(enc_h.values())
    print("implied PLM encode cost per library (GPU-hours), scaled from one measurement")
    for ds in S.DATASETS:
        print(f"  {ds:5s} {res[ds] / 1e6:8.1f} M residues  {enc_h[ds]:6.2f} GPU-h")
    print(f"  all four                    {total_enc_h:6.2f} GPU-h per representation")

    runs = S.load_runs()
    runs = runs[runs["n_start"] <= S.PRIMARY_NSTART_MAX]
    per_cell = int(runs.groupby(["dataset", "embedding"], observed=True).size().median())
    print(f"\n  runs sharing one (library, representation) encoding: {per_cell:,} (median)")

    rows = []
    for r in fr.itertuples():
        plm = is_plm(r.embedding)
        amort_corpus = (total_enc_h / (per_cell * len(S.DATASETS))) if plm else 0.0
        amort_campaign = (total_enc_h / len(S.DATASETS)) if plm else 0.0
        rows.append({
            "combo": r.combo, "embedding": r.embedding, "model": r.model,
            "is_plm": plm, "success_ratio": r.success_ratio,
            "fit_hours": r.cpu_hours_per_run,
            "corpus_hours": r.cpu_hours_per_run + amort_corpus,
            "campaign_hours": r.cpu_hours_per_run + amort_campaign})
    F = pd.DataFrame(rows)

    print("\n  frontier under each convention (hours per run)")
    print(f"  {'combination':32s} {'fit only':>10s} {'per corpus':>11s} {'per campaign':>13s}")
    for r in F.itertuples():
        print(f"  {r.combo:32s} {r.fit_hours:10.4f} {r.corpus_hours:11.4f} "
              f"{r.campaign_hours:13.4f}")

    def frontier(df: pd.DataFrame, col: str) -> pd.DataFrame:
        d = df.sort_values(col).reset_index(drop=True)
        keep, best = [], -np.inf
        for r in d.itertuples():
            if r.success_ratio > best:
                keep.append(r.Index); best = r.success_ratio
        return d.loc[keep]

    out = {"encode_hours_per_representation_all_libraries": round(total_enc_h, 2),
           "runs_sharing_one_encoding": per_cell}
    for lab, col in (("fit_only", "fit_hours"), ("per_corpus", "corpus_hours"),
                     ("per_campaign", "campaign_hours")):
        f = frontier(F, col)
        n_ridge = int((f["model"] == "ridge").sum())
        print(f"\n  {lab}: {len(f)} frontier points, ridge holds {n_ridge}; "
              f"cheapest is {f.iloc[0]['combo']}")
        out[f"{lab}_n_points"] = int(len(f))
        out[f"{lab}_n_ridge"] = n_ridge
        out[f"{lab}_cheapest"] = str(f.iloc[0]["combo"])
        out[f"{lab}_cheapest_is_plm"] = bool(f.iloc[0]["is_plm"])

    F.to_csv(T / "amortised_frontier.csv", index=False)
    (T / "amortised_frontier.json").write_text(json.dumps(out, indent=2, sort_keys=True))
    print(f"\nwrote 1 table + amortised_frontier.json")


if __name__ == "__main__":
    main()
