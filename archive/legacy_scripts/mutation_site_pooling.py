#!/usr/bin/env python
# MLDEx - YAP1 mutation-site pooling vs full-sequence mean pooling (Part 8, JCIM)
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""YAP1 mutation-site pooling vs full-sequence mean pooling (Part 8, JCIM).

Signal-dilution hypothesis: averaging a PLM's per-residue embedding over the
WHOLE sequence may dilute the mutation signal; pooling only the mutated-site
residues may rank better. We test this with 60 PAIRED single train/eval fits on
IDENTICAL splits (NOT full 40-cycle MLDE):

    YAP1 x {esmc_600m, prost_t5} x {rf, elastic_net} x nStart{100,500,1000}
         x seeds 42-46  =  60 paired fits.

``--stream``: per sequence, compute the per-residue embedding, derive the
full-mean vector and the mutation-site-mean vector, keep only the two pooled
vectors, and free the per-residue tensor (no giant per-residue cache).

Primary metric: site_pool_spearman - mean_pool_spearman on the held-out set;
NDCG@10 and NDCG@50 reported on the same held-out set. Skip-reports (no crash)
if the PLM/GPU is unavailable or if mutation positions fall outside the stored
sequence (e.g. YAP1's full-protein numbering vs its domain sequence).

Outputs:
  analysis/output/mutation_site_pooling_YAP1.csv
  analysis/output/mutation_site_pooling_YAP1_paired_tests.csv
  Plots/phase3/mutation_site_pooling_YAP1.svg / .html
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "Code"))
from src.metrics import ndcg_at_k, spearman_correlation  # noqa: E402

OUT_DIR = REPO_ROOT / "analysis" / "output"
PLOT_DIR = REPO_ROOT / "Plots" / "phase3"
DEFAULT_EMBEDDINGS = ["esmc_600m", "prost_t5"]
DEFAULT_MODELS = ["rf", "elastic_net"]
DEFAULT_NSTART = [100, 500, 1000]
DEFAULT_SEEDS = [42, 43, 44, 45, 46]
EVAL_HOLDOUT = 2000


def mutation_site_pool(residue_emb, mutant_id):
    """Average only the residue embeddings at the mutated positions (0-based)."""
    import torch
    positions = [int(m[1:-1]) - 1 for m in str(mutant_id).split(":")]
    n = residue_emb.shape[0]
    if any(p < 0 or p >= n for p in positions):
        raise ValueError(f"mutation position outside sequence (len={n}) for '{mutant_id}'")
    if isinstance(residue_emb, torch.Tensor):
        return residue_emb[positions, :].mean(dim=0)
    arr = np.asarray(residue_emb)
    return arr[positions, :].mean(axis=0)


def stream_pooled(df_sample, repr_type, batch_size=4):
    """Stream per-residue embeddings; return (mean_X, site_X, y) pooled vectors only."""
    from src.generate_encodings import generate_sequence_encodings
    mean_X, site_X, y = [], [], []
    seqs = df_sample["mutated_sequence"].tolist()
    ids = df_sample["mutant"].tolist()
    scores = df_sample["Norm_Score_1"].tolist()
    for start in range(0, len(seqs), batch_size):
        chunk_seqs = seqs[start:start + batch_size]
        chunk_ids = ids[start:start + batch_size]
        chunk_y = scores[start:start + batch_size]
        embs = generate_sequence_encodings(repr_type, chunk_seqs, return_per_residue=True)
        for emb, mid, sc in zip(embs, chunk_ids, chunk_y):
            mean_vec = (emb.mean(dim=0) if hasattr(emb, "mean") else np.asarray(emb).mean(0))
            site_vec = mutation_site_pool(emb, mid)
            mean_X.append(np.asarray(mean_vec.detach().cpu() if hasattr(mean_vec, "detach") else mean_vec))
            site_X.append(np.asarray(site_vec.detach().cpu() if hasattr(site_vec, "detach") else site_vec))
            y.append(float(sc))
            del emb  # free per-residue tensor
    return mean_X, site_X, y


def _fit_eval(x_arr, y, train_n, model_type, seed):
    from src.prediction_models import ActivityPredictor
    p = ActivityPredictor(model_type=model_type, x_arr=x_arr[:train_n], y_arr=y[:train_n],
                          params={}, seed=seed, shuffle_data=False)
    p.train(k_folds=3)
    x_eval, y_eval = x_arr[train_n:], y[train_n:]
    if not x_eval:
        return {"spearman": float("nan"), "ndcg_10": float("nan"), "ndcg_50": float("nan")}
    y_pred = list(p.predict(x_eval))
    return {
        "spearman": spearman_correlation(y_eval, y_pred),
        "ndcg_10": ndcg_at_k(y_eval, y_pred, 10),
        "ndcg_50": ndcg_at_k(y_eval, y_pred, 50),
    }


def run_one(dataset, repr_type, model_type, n_start, seed):
    df = pd.read_csv(REPO_ROOT / "Data" / "Protein_Gym_Datasets" / f"{dataset}.csv")
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(df), size=min(n_start + EVAL_HOLDOUT, len(df)), replace=False)
    sample = df.iloc[idx].reset_index(drop=True)
    mean_X, site_X, y = stream_pooled(sample, repr_type)
    train_n = min(n_start, max(1, len(y) - 50))
    mean_res = _fit_eval(mean_X, y, train_n, model_type, seed)
    site_res = _fit_eval(site_X, y, train_n, model_type, seed)
    return {
        "dataset": dataset, "embedding": repr_type, "model": model_type,
        "n_start": n_start, "seed": seed,
        "mean_pool_spearman": mean_res["spearman"], "site_pool_spearman": site_res["spearman"],
        "mean_pool_ndcg_10": mean_res["ndcg_10"], "site_pool_ndcg_10": site_res["ndcg_10"],
        "mean_pool_ndcg_50": mean_res["ndcg_50"], "site_pool_ndcg_50": site_res["ndcg_50"],
        "spearman_delta": site_res["spearman"] - mean_res["spearman"],
    }


def paired_tests(df):
    from scipy.stats import ttest_rel, wilcoxon
    rows = []
    for keys, g in df.groupby(["embedding", "model"]):
        g = g.dropna(subset=["site_pool_spearman", "mean_pool_spearman"])
        if len(g) < 2:
            continue
        site = g["site_pool_spearman"].to_numpy()
        mean = g["mean_pool_spearman"].to_numpy()
        try:
            t_p = float(ttest_rel(site, mean).pvalue)
        except Exception:
            t_p = float("nan")
        try:
            w_p = float(wilcoxon(site, mean).pvalue)
        except Exception:
            w_p = float("nan")
        rows.append({"embedding": keys[0], "model": keys[1], "n_pairs": len(g),
                     "mean_spearman_delta": float((site - mean).mean()),
                     "paired_t_p": t_p, "wilcoxon_p": w_p})
    return pd.DataFrame(rows)


def write_plot(df):
    if df.empty:
        return
    import plotly.graph_objects as go
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    agg = df.groupby(["embedding", "model"])["spearman_delta"].mean().reset_index()
    fig = go.Figure(go.Bar(x=agg["embedding"] + "-" + agg["model"], y=agg["spearman_delta"]))
    fig.update_layout(title="YAP1 mutation-site vs mean pooling (Spearman delta)",
                      xaxis_title="embedding-model",
                      yaxis_title="site_pool - mean_pool Spearman",
                      template="plotly_white", width=800, height=520)
    fig.write_image(str(PLOT_DIR / "mutation_site_pooling_YAP1.svg"))
    fig.write_html(str(PLOT_DIR / "mutation_site_pooling_YAP1.html"),
                   include_plotlyjs=True, full_html=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="YAP1")
    ap.add_argument("--stream", action="store_true", default=True)
    ap.add_argument("--embeddings", nargs="+", default=DEFAULT_EMBEDDINGS)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--n-start", nargs="+", type=int, default=DEFAULT_NSTART)
    ap.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    args = ap.parse_args(argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, skips = [], []
    for repr_type in args.embeddings:
        for model_type in args.models:
            for n_start in args.n_start:
                for seed in args.seeds:
                    tag = f"{args.dataset}/{repr_type}/{model_type}/n{n_start}/s{seed}"
                    try:
                        rows.append(run_one(args.dataset, repr_type, model_type, n_start, seed))
                        print(f"[pool] {tag}: delta={rows[-1]['spearman_delta']:.3f}")
                    except Exception as e:
                        skips.append({"config": tag, "reason": f"{type(e).__name__}: {e}"})
                        print(f"[pool] {tag}: SKIP ({type(e).__name__}: {e})")

    df = pd.DataFrame(rows)
    out_csv = OUT_DIR / f"mutation_site_pooling_{args.dataset}.csv"
    df.to_csv(out_csv, index=False)
    pt = paired_tests(df) if not df.empty else pd.DataFrame()
    pt.to_csv(OUT_DIR / f"mutation_site_pooling_{args.dataset}_paired_tests.csv", index=False)
    if skips:
        pd.DataFrame(skips).to_csv(OUT_DIR / f"mutation_site_pooling_{args.dataset}_skips.csv", index=False)
    write_plot(df)

    if df.empty:
        print(f"[pool] {args.dataset}: no fits completed (PLM/GPU unavailable or position "
              f"numbering mismatch). Skip-report at "
              f"analysis/output/mutation_site_pooling_{args.dataset}_skips.csv. "
              f"Run on HPC with PLM embeddings / a full-length sequence.")
    else:
        print(f"[pool] {len(df)} fits -> {out_csv}; mean spearman_delta = "
              f"{df['spearman_delta'].mean():.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
