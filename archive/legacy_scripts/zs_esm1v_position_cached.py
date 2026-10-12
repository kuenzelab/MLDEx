#!/usr/bin/env python
# MLDEx - ESM-1v zero-shot baseline with PER-POSITION caching (Part 6, JCIM)
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""ESM-1v zero-shot baseline with PER-POSITION caching (Part 6, JCIM).

The naive ESM-1v masked-marginal baseline runs a forward pass per mutant, which
is infeasible for PHOT (167k mutants). For a substitution library, every mutant
only touches a handful of positions, and the single-site masked marginal at a
position is identical regardless of which mutant requested it. So we:

  1. collect the unique mutated positions across the dataset;
  2. mask each unique position ONCE on the WT context and run ESM-1v once,
     storing log-probs for all 20 amino acids at that position;
  3. score every mutant additively by summing logP(mut_aa) - logP(wt_aa) over
     its positions — NO per-mutant forward pass.

This reduces forward passes from O(#mutants) to O(#unique positions) (<= protein
length). Caches go to analysis/cache/esm1v/<DATASET>_position_log_probs.pt.

GPU hygiene: one dataset at a time, batch 1, FP32 by default (--fp16 optional,
only after a finite FP32 validation), model released after each dataset.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "Code"))
from src.metrics import ndcg_at_k, pearson_correlation, spearman_correlation  # noqa: E402

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AA_ORDER)}

DATASETS = ["YAP1", "GFP", "RASK", "PHOT"]  # smallest first (validate on YAP1)
CACHE_DIR = REPO_ROOT / "analysis" / "cache" / "esm1v"
OUT_DIR = REPO_ROOT / "analysis" / "output"


# --------------------------------------------------------------------------- #
# Pure scoring logic (importable, no ESM needed -> unit-testable)
# --------------------------------------------------------------------------- #
def parse_mutations(mutant_id):
    """'A23C:G45T' -> [('A', 23, 'C'), ('G', 45, 'T')]."""
    out = []
    for mut in str(mutant_id).split(":"):
        out.append((mut[0], int(mut[1:-1]), mut[-1]))
    return out


def unique_positions(mutant_ids):
    pos = set()
    for mid in mutant_ids:
        for _, p, _ in parse_mutations(mid):
            pos.add(p)
    return sorted(pos)


def score_mutant_from_cache(mutant_id, pos_logprobs):
    """Additive multi-site score from cached per-position 20-AA log-probs.

    pos_logprobs maps a 1-based position to a length-20 array in AA_ORDER order.
    """
    total = 0.0
    for wt_aa, pos, mut_aa in parse_mutations(mutant_id):
        lp = pos_logprobs[pos]
        total += float(lp[AA_IDX[mut_aa]] - lp[AA_IDX[wt_aa]])
    return total


def score_mutant_naive(mutant_id, per_position_logprob_fn):
    """Reference scorer that 'recomputes' per-position log-probs on demand.

    Used to prove the cached path equals a naive per-mutant recompute when both
    see the same per-position distributions.
    """
    total = 0.0
    for wt_aa, pos, mut_aa in parse_mutations(mutant_id):
        lp = per_position_logprob_fn(pos)
        total += float(lp[AA_IDX[mut_aa]] - lp[AA_IDX[wt_aa]])
    return total


def determine_wt_sequence(df):
    first = df.iloc[0]
    seq = list(first["mutated_sequence"])
    for wt_aa, pos, _ in parse_mutations(first["mutant"]):
        if 0 <= pos - 1 < len(seq):  # guard full-protein numbering vs domain sequence
            seq[pos - 1] = wt_aa
    return "".join(seq)


def top_percent_enrichment(y_true, y_pred, pct):
    """Enrichment factor of the predicted top pct% over random expectation."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    k = max(1, int(round(n * pct / 100.0)))
    pred_top = set(np.argsort(-y_pred)[:k].tolist())
    true_top = set(np.argsort(-y_true)[:k].tolist())
    hits = len(pred_top & true_top)
    # (hits/k) observed precision divided by (k/n) random precision.
    return float(hits * n / (k * k))


def compute_metrics(dataset, y_true, y_pred):
    return {
        "dataset": dataset,
        "n_mutants": int(len(y_true)),
        "spearman": spearman_correlation(y_true, y_pred),
        "pearson": pearson_correlation(y_true, y_pred),
        "ndcg_10": ndcg_at_k(y_true, y_pred, 10),
        "ndcg_20": ndcg_at_k(y_true, y_pred, 20),
        "ndcg_50": ndcg_at_k(y_true, y_pred, 50),
        "ndcg_100": ndcg_at_k(y_true, y_pred, 100),
        "top_1_percent_enrichment": top_percent_enrichment(y_true, y_pred, 1.0),
        "top_0.5_percent_enrichment": top_percent_enrichment(y_true, y_pred, 0.5),
        "top_0.1_percent_enrichment": top_percent_enrichment(y_true, y_pred, 0.1),
    }


# --------------------------------------------------------------------------- #
# ESM-1v forward passes (only path that needs a GPU + fair-esm)
# --------------------------------------------------------------------------- #
def build_position_logprobs(model, alphabet, batch_converter, wt_seq, positions, device):
    import torch
    _, _, tokens = batch_converter([("wt", wt_seq)])
    tokens = tokens.to(device)
    esm_cols = [alphabet.get_idx(a) for a in AA_ORDER]
    out = {}
    with torch.no_grad():
        for pos in positions:
            masked = tokens.clone()
            masked[0, pos] = alphabet.mask_idx  # BOS at index 0 -> 1-based pos == token idx
            logits = model(masked)["logits"][0, pos].float()
            lp = torch.log_softmax(logits, dim=-1)
            out[pos] = lp[esm_cols].cpu().numpy()
    return out


def score_dataset(dataset, fp16=False, force=False):
    import torch
    df = pd.read_csv(REPO_ROOT / "Data" / "Protein_Gym_Datasets" / f"{dataset}.csv")
    positions = unique_positions(df["mutant"])
    stored_len = len(str(df.iloc[0]["mutated_sequence"]))
    # Some datasets (e.g. YAP1) number mutations in FULL-protein coordinates while
    # storing only a short domain sequence. Position-masking then refers to residues
    # outside the stored sequence — skip with a clear reason rather than mis-scoring.
    if positions and max(positions) > stored_len:
        raise ValueError(
            f"{dataset}: mutation positions go up to {max(positions)} but only a "
            f"{stored_len}-residue sequence is stored (full-protein numbering); "
            "ESM-1v position masking needs the full-length sequence."
        )
    wt_seq = determine_wt_sequence(df)
    print(f"[esm1v] {dataset}: {len(df)} mutants, {len(positions)} unique positions, "
          f"|WT|={len(wt_seq)}")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{dataset}_position_log_probs.pt"
    if cache_path.exists() and not force:
        blob = torch.load(cache_path, weights_only=False)
        pos_logprobs = {int(k): np.asarray(v) for k, v in blob["logprobs"].items()}
        print(f"[esm1v] {dataset}: loaded cached position log-probs ({cache_path.name})")
    else:
        import esm
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, alphabet = esm.pretrained.esm1v_t33_650M_UR90S_1()
        model.eval().to(device)
        if fp16 and device == "cuda":
            model.half()
        batch_converter = alphabet.get_batch_converter()
        pos_logprobs = build_position_logprobs(model, alphabet, batch_converter,
                                               wt_seq, positions, device)
        if fp16 and not np.all(np.isfinite(np.concatenate(list(pos_logprobs.values())))):
            raise SystemExit(f"[esm1v] {dataset}: non-finite log-probs under --fp16; rerun FP32")
        torch.save({"logprobs": {int(k): v for k, v in pos_logprobs.items()},
                    "wt_sequence": wt_seq, "aa_order": AA_ORDER}, cache_path)
        print(f"[esm1v] {dataset}: wrote cache -> {cache_path}")
        # release GPU before the next dataset
        model.cpu()
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    scores = [score_mutant_from_cache(mid, pos_logprobs) for mid in df["mutant"]]
    score_df = pd.DataFrame({"dataset": dataset, "mutant": df["mutant"],
                             "esm1v_score": scores, "true_score": df["Norm_Score_1"]})
    metrics = compute_metrics(dataset, df["Norm_Score_1"].to_numpy(), np.asarray(scores))
    return score_df, metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--fp16", action="store_true", help="half precision (validate FP32 first)")
    ap.add_argument("--force", action="store_true", help="recompute even if a cache exists")
    args = ap.parse_args(argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_scores, all_metrics = [], []
    for dataset in args.datasets:
        try:
            score_df, metrics = score_dataset(dataset, fp16=args.fp16, force=args.force)
        except Exception as e:
            print(f"[esm1v] {dataset}: SKIPPED ({type(e).__name__}: {e})")
            continue
        all_scores.append(score_df)
        all_metrics.append(metrics)
        print(f"[esm1v] {dataset}: spearman={metrics['spearman']:.3f} "
              f"ndcg@10={metrics['ndcg_10']:.3f} "
              f"top1%EF={metrics['top_1_percent_enrichment']:.2f}")

    if all_scores:
        pd.concat(all_scores, ignore_index=True).to_csv(OUT_DIR / "zs_esm1v_scores.csv", index=False)
        pd.DataFrame(all_metrics).to_csv(OUT_DIR / "zs_esm1v_metrics.csv", index=False)
        print(f"[esm1v] wrote zs_esm1v_scores.csv + zs_esm1v_metrics.csv ({len(all_metrics)} datasets)")
    else:
        print("[esm1v] no datasets scored (fair-esm/GPU unavailable?). Scripts + cache plan ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
