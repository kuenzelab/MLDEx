# MLDEx - Zero-shot baseline: ESM-1v masked-marginal log-likelihood ratio
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""
Zero-shot baseline: ESM-1v masked-marginal log-likelihood ratio.
ESM-1v (650M, fp32 ~2.6 GB) fits comfortably on an RTX 3070 Ti with batch_size=1.
Single-position masked marginals (Meier et al. 2021), the standard ProteinGym approach.

This is a single local job (run PHOT overnight if needed), not an HPC submission.
Speed-up: model.half() roughly halves per-mutant latency and still fits in 8 GB.
"""
import sys
from pathlib import Path

import torch
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))

DATASETS = ["GFP", "PHOT", "RASK", "YAP1"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_esm1v(half: bool = False):
    import esm  # imported lazily so this module is importable without fair-esm
    model, alphabet = esm.pretrained.esm1v_t33_650M_UR90S_1()
    model.eval().to(DEVICE)
    if half and DEVICE == "cuda":
        model.half()
    batch_converter = alphabet.get_batch_converter()
    return model, alphabet, batch_converter


def _determine_wt_sequence(df: pd.DataFrame) -> str:
    first = df.iloc[0]
    seq = list(first["mutated_sequence"])
    for mut in str(first["mutant"]).split(":"):
        pos = int(mut[1:-1]) - 1
        seq[pos] = mut[0]
    return "".join(seq)


@torch.no_grad()
def masked_marginal_score(model, alphabet, batch_converter,
                          wt_sequence: str, mutant_id: str) -> float:
    """
    Sum over mutated positions of  log P(mut_aa | masked context) - log P(wt_aa | masked context).
    mutant_id format: "A23C:G45T" (wt_aa + 1-based pos + mut_aa, colon-separated).
    Token layout has BOS at index 0, so 1-based residue position p -> token index p.
    """
    _, _, tokens = batch_converter([("seq", wt_sequence)])
    tokens = tokens.to(DEVICE)

    total = 0.0
    for mutation in mutant_id.split(":"):
        wt_aa, pos, mut_aa = mutation[0], int(mutation[1:-1]), mutation[-1]
        tok_idx = pos  # +1 BOS offset
        masked = tokens.clone()
        masked[0, tok_idx] = alphabet.mask_idx
        logits = model(masked)["logits"]
        log_probs = torch.log_softmax(logits[0, tok_idx].float(), dim=-1)
        total += (log_probs[alphabet.get_idx(mut_aa)] - log_probs[alphabet.get_idx(wt_aa)]).item()
    return total


def main(half: bool = False):
    model, alphabet, batch_converter = load_esm1v(half=half)
    out_rows = []

    for dataset in DATASETS:
        df = pd.read_csv(f"Data/Protein_Gym_Datasets/{dataset}.csv")
        wt_sequence = _determine_wt_sequence(df)
        print(f"Scoring {dataset}: {len(df)} mutants...")
        for i, row in df.iterrows():
            score = masked_marginal_score(model, alphabet, batch_converter,
                                          wt_sequence, str(row["mutant"]))
            out_rows.append({"dataset": dataset, "mutant": row["mutant"],
                             "esm1v_score": score, "true_score": row["Norm_Score_1"]})
            if i % 5000 == 0:
                print(f"  {i}/{len(df)} done")

    out_df = pd.DataFrame(out_rows)
    out_path = Path("analysis/output/zs_esm1v_scores.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"Wrote {len(out_df)} rows -> {out_path}")

    from scipy.stats import spearmanr
    for dataset, grp in out_df.groupby("dataset"):
        rho, p = spearmanr(grp["esm1v_score"], grp["true_score"])
        print(f"{dataset}: SRCC(ESM-1v, true_score) = {rho:.3f} (p={p:.2e})")


if __name__ == "__main__":
    main(half="--half" in sys.argv)
