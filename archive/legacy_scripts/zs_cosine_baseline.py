# MLDEx - Zero-shot baseline: cosine similarity between mutant and WT embedding
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""
Zero-shot baseline: cosine similarity between mutant and WT embedding.
Uses ALREADY-STORED ProstT5/ESMC embeddings when present — no GPU, no new encoding.
If a dataset/repr has no stored embeddings, it is skipped (this machine currently has
no Data/Embeddings/ cache; run the encoders first to populate it).

Hypothesis: smaller cosine distance from WT = more conservative mutation = often higher
fitness (the relationship is protein-dependent; this is a baseline, not a claim).
"""
import sys
from pathlib import Path

import torch
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))

EMB_BASE = Path("Data/Embeddings")     # stored mean-pooled embeddings, if available
DATASETS = ["GFP", "PHOT", "RASK", "YAP1"]
REPR_TYPES = ["prost_t5", "esmc_600m"]


def cosine_distance_to_wt(wt_emb: torch.Tensor, mut_emb: torch.Tensor) -> float:
    cos_sim = torch.nn.functional.cosine_similarity(
        wt_emb.unsqueeze(0), mut_emb.unsqueeze(0)
    ).item()
    return 1.0 - cos_sim   # distance: 0 = identical to WT


def _determine_wt_sequence(df: pd.DataFrame) -> str:
    """Reconstruct the wildtype sequence the same way the benchmark does:
    revert the first mutant using its own id (A23C -> put A at pos 23)."""
    first = df.iloc[0]
    seq = list(first["mutated_sequence"])
    for mut in str(first["mutant"]).split(":"):
        pos = int(mut[1:-1]) - 1
        seq[pos] = mut[0]
    return "".join(seq)


def load_wt_embedding(dataset: str, repr_type: str, df: pd.DataFrame) -> torch.Tensor:
    """WT embedding from a stored 'WT.pt' if present, else computed on the fly via the
    Phase-1-fixed encoder (single forward pass, trivial on the 3070 Ti)."""
    wt_path = EMB_BASE / dataset / repr_type / "WT.pt"
    if wt_path.exists():
        return torch.load(wt_path, map_location="cpu", weights_only=True)
    from src.generate_encodings import generate_sequence_encodings
    wt_seq = _determine_wt_sequence(df)
    return generate_sequence_encodings(repr_type, [wt_seq])[0]


def main():
    # metric columns identical to the ESM-1v baseline (where computable)
    from analysis.zs_esm1v_position_cached import compute_metrics

    out_rows, metric_rows, missing = [], [], []
    for dataset in DATASETS:
        df = pd.read_csv(f"Data/Protein_Gym_Datasets/{dataset}.csv")
        for repr_type in REPR_TYPES:
            emb_dir = EMB_BASE / dataset / repr_type
            if not emb_dir.exists() or not any(emb_dir.glob("*.pt")):
                reason = f"no stored embeddings at {emb_dir}"
                print(f"SKIP {dataset}/{repr_type}: {reason}")
                missing.append({"dataset": dataset, "repr_type": repr_type, "reason": reason})
                continue
            try:
                wt_emb = load_wt_embedding(dataset, repr_type, df)
            except Exception as e:
                reason = f"could not obtain WT embedding ({e})"
                print(f"SKIP {dataset}/{repr_type}: {reason}")
                missing.append({"dataset": dataset, "repr_type": repr_type, "reason": reason})
                continue

            grp_rows = []
            for _, row in df.iterrows():
                emb_path = emb_dir / f"{row['mutant']}.pt"
                if not emb_path.exists():
                    continue
                mut_emb = torch.load(emb_path, map_location="cpu", weights_only=True)
                grp_rows.append({
                    "dataset": dataset, "repr_type": repr_type, "mutant": row["mutant"],
                    "cosine_distance": cosine_distance_to_wt(wt_emb, mut_emb),
                    "true_score": row["Norm_Score_1"],
                })
            if not grp_rows:
                missing.append({"dataset": dataset, "repr_type": repr_type,
                                "reason": "embedding dir present but no per-mutant .pt matched"})
                continue
            out_rows.extend(grp_rows)
            g = pd.DataFrame(grp_rows)
            # smaller cosine distance = more WT-like; predicted score = -distance
            m = compute_metrics(dataset, g["true_score"].to_numpy(),
                                (-g["cosine_distance"]).to_numpy())
            m["repr_type"] = repr_type
            metric_rows.append(m)

    out_dir = Path("analysis/output")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out_rows).to_csv(out_dir / "zs_cosine_scores.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(out_dir / "zs_cosine_metrics.csv", index=False)
    pd.DataFrame(missing).to_csv(out_dir / "zs_cosine_missing_embeddings.csv", index=False)
    print(f"Wrote {len(out_rows)} score rows, {len(metric_rows)} metric rows, "
          f"{len(missing)} missing-embedding rows -> analysis/output/")
    if missing and not out_rows:
        print("NOTE: no stored embeddings on this machine; cosine ZS is a documented skip "
              "report. Populate Data/Embeddings/ (do NOT regenerate PHOT locally) to compute it.")


if __name__ == "__main__":
    main()
