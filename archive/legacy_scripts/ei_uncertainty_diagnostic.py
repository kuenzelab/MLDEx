#!/usr/bin/env python
# MLDEx - EI predictive-uncertainty diagnostic (Part 3, JCIM-critical)
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""EI predictive-uncertainty diagnostic (Part 3, JCIM-critical).

Expected Improvement needs a per-candidate predictive standard deviation. If a
model type silently yields ~zero variance, EI collapses to greedy and the GFP
acquisition ablation (Part 5) becomes a NULL ARTIFACT rather than a finding.

The MAP benchmark does NOT fit each regressor as a single deterministic model:
it trains a k-fold ENSEMBLE (``train(k_folds=5)``) and takes the spread across
the fold-models as EI's sigma (``predict(average_fold_results=False)``). So even
SVR — deterministic as a single fit — gets a non-degenerate sigma from the
ensemble. This script measures that empirically per model type and emits a
verdict that GATES Part 5.

Uncertainty sources distinguished:
  * ``kfold_ensemble_spread`` — std across the k fold-models' predictions (what
    the benchmark actually uses for EI/UCB).
  * ``tree_variance``        — RF-native std across trees (available even for a
    single RF; reported as a supplementary source).
  * ``none``                 — single deterministic model, no usable spread.
"""
import argparse
import os
import sys

import numpy as np
from scipy.stats import norm, kendalltau

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "Code"))

import src.prediction_models as pm          # noqa: E402
import src.generate_encodings as ge          # noqa: E402

ZERO_TOL = 1e-9


# --------------------------------------------------------------------------- #
# Uncertainty-source measurement (importable for tests)
# --------------------------------------------------------------------------- #
def _prep_2d(x_list):
    """Mirror ActivityPredictor.predict's sklearn prep: tensor->numpy, ravel."""
    rows = []
    for e in x_list:
        if hasattr(e, "detach"):
            e = e.detach().cpu().numpy()
        rows.append(np.ravel(np.asarray(e, dtype=np.float64)))
    return np.asarray(rows)


def fold_ensemble_std(predictor, x_pool):
    """Mean and std across the k fold-models, plus the number of fold-models."""
    per_fold = predictor.predict(x_pool, average_fold_results=False)
    stack = np.stack([np.ravel(np.asarray(p, dtype=np.float64)) for p in per_fold], axis=0)
    return stack.mean(axis=0), stack.std(axis=0), stack.shape[0]


def tree_variance_std(predictor, x_pool):
    """RF-native per-candidate std across trees (averaged over fold-models)."""
    if predictor._model_type != "rf":
        return None
    X = _prep_2d(x_pool)
    fold_stds = []
    for model in predictor.get_model():
        estimators = getattr(model, "estimators_", None)
        if not estimators:
            return None
        tree_preds = np.stack([t.predict(X) for t in estimators], axis=0)
        fold_stds.append(tree_preds.std(axis=0))
    return np.mean(np.stack(fold_stds, axis=0), axis=0)


def _nondegenerate(std):
    return (std is not None and std.size > 0
            and np.median(std) > ZERO_TOL and np.mean(std <= ZERO_TOL) < 0.99)


def classify_std_source(predictor, x_pool):
    """Classify the usable predictive-std source for a trained predictor."""
    mean, fold_std, n_models = fold_ensemble_std(predictor, x_pool)
    tree_std = tree_variance_std(predictor, x_pool)
    if n_models > 1 and _nondegenerate(fold_std):
        source, std = "kfold_ensemble_spread", fold_std
    elif _nondegenerate(tree_std):
        source, std = "tree_variance", tree_std
    else:
        source, std = "none", fold_std
    return {"source": source, "std": std, "fold_std": fold_std,
            "tree_std": tree_std, "n_models": n_models, "mean": mean}


def ei_acquisition(mean, std, y_best, xi=0.01):
    """Expected Improvement (same formula the benchmark uses)."""
    mean = np.asarray(mean, dtype=np.float64)
    std = np.asarray(std, dtype=np.float64)
    improve = mean - y_best - xi
    Z = np.divide(improve, std, out=np.zeros_like(improve), where=std > 0)
    acq = improve * norm.cdf(Z) + std * norm.pdf(Z)
    acq[std == 0] = 0.0
    return acq


def ordering_differs(mean, acq, k):
    """Whether EI's ranking differs from greedy's (top-k set, and Kendall tau)."""
    greedy = np.argsort(-np.asarray(mean))
    ei = np.argsort(-np.asarray(acq))
    k = min(k, len(mean))
    topk_diff = set(greedy[:k].tolist()) != set(ei[:k].tolist())
    tau = float(kendalltau(greedy, ei).correlation) if len(mean) > 2 else float("nan")
    return bool(topk_diff), tau


# --------------------------------------------------------------------------- #
# GFP sample + per-model diagnostic
# --------------------------------------------------------------------------- #
def load_gfp_sample(n_start, n_pool, seed, embedding):
    import pandas as pd
    path = os.path.join(REPO_ROOT, "Data", "Protein_Gym_Datasets", "GFP.csv")
    df = pd.read_csv(path)
    seq_col = "mutated_sequence" if "mutated_sequence" in df.columns else df.columns[1]
    df = df[[seq_col, "Norm_Score_1"]].dropna()
    df = df.sample(min(n_start + n_pool, len(df)), random_state=seed).reset_index(drop=True)
    train = df.iloc[:n_start]
    pool = df.iloc[n_start:n_start + n_pool]
    enc = ge.generate_sequence_encodings(embedding, list(df[seq_col]))
    x_train = enc[:n_start]
    x_pool = enc[n_start:n_start + n_pool]
    return (x_train, train["Norm_Score_1"].tolist(),
            x_pool, pool["Norm_Score_1"].tolist())


def diagnose_model(model_type, x_train, y_train, x_pool, k_folds, n_gain, seed):
    predictor = pm.ActivityPredictor(model_type=model_type, x_arr=x_train,
                                     y_arr=y_train, shuffle_data=True, seed=seed)
    predictor.train(k_folds=k_folds)
    info = classify_std_source(predictor, x_pool)
    std = info["std"]
    y_best = float(max(y_train))
    acq = ei_acquisition(info["mean"], std, y_best)
    topk_diff, tau = ordering_differs(info["mean"], acq, n_gain)
    return {
        "model": model_type,
        "source": info["source"],
        "n_fold_models": info["n_models"],
        "frac_zero_std": float(np.mean(std <= ZERO_TOL)),
        "min_std": float(np.min(std)),
        "median_std": float(np.median(std)),
        "max_std": float(np.max(std)),
        "tree_variance_available": info["tree_std"] is not None,
        "ei_topk_differs_from_greedy": topk_diff,
        "kendall_tau_greedy_vs_ei": tau,
        "usable_std": info["source"] != "none",
    }


def decide_verdict(results):
    usable = [r["usable_std"] for r in results]
    ei_diff = [r["ei_topk_differs_from_greedy"] for r in results]
    if all(usable) and all(ei_diff):
        return "EI_VALID"
    if any(usable):
        return "EI_FALLBACK"
    return "EI_BROKEN"


def write_report(results, verdict, params, out_path):
    lines = ["# EI Uncertainty Diagnostic (Part 3)", ""]
    lines.append(f"**Verdict: `{verdict}`**")
    lines.append("")
    lines.append(f"- dataset: GFP, n_start={params['n_start']}, n_pool={params['n_pool']}, "
                 f"embedding={params['embedding']}, k_folds={params['k_folds']}, "
                 f"seed={params['seed']}")
    lines.append("- EI sigma source in the benchmark = spread across the k fold-models "
                 "(`predict(average_fold_results=False)`).")
    lines.append("")
    cols = ["model", "source", "n_fold_models", "frac_zero_std", "min_std",
            "median_std", "max_std", "tree_variance_available",
            "ei_topk_differs_from_greedy", "kendall_tau_greedy_vs_ei", "usable_std"]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "---|" * len(cols))
    for r in results:
        def fmt(v):
            return f"{v:.4g}" if isinstance(v, float) else str(v)
        lines.append("| " + " | ".join(fmt(r[c]) for c in cols) + " |")
    lines.append("")
    if verdict == "EI_VALID":
        lines.append("**Interpretation:** every ablation model type yields a non-degenerate "
                     "predictive std (via the k-fold ensemble) and EI's ordering differs from "
                     "greedy. Part 5 may launch. The single-deterministic-SVR concern does not "
                     "apply because the benchmark never predicts from a single SVR fit.")
    elif verdict == "EI_FALLBACK":
        lines.append("**Interpretation:** at least one ablation model type yields ~zero variance "
                     "(EI ≈ greedy for it). RECOMMENDATION: (a) use k-fold ensemble spread for that "
                     "combo, (b) drop that combo from the EI ablation and state why, or (c) add a "
                     "bootstrap/MC-dropout ensemble. Resolve and document before Part 5.")
    else:
        lines.append("**Interpretation:** EI cannot produce a usable std for the chosen combos. "
                     "Fix the uncertainty source before running Part 5.")
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-start", type=int, default=500)
    ap.add_argument("--n-pool", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k-folds", type=int, default=5)
    ap.add_argument("--n-gain", type=int, default=10)
    ap.add_argument("--embedding", default="georgiev",
                    help="otf embedding for the diagnostic (model-agnostic conclusion)")
    ap.add_argument("--models", nargs="+", default=["svr", "rf"])
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "analysis", "output",
                                                  "ei_uncertainty_diagnostic.md"))
    args = ap.parse_args(argv)

    print(f"[ei_diag] loading GFP sample (n_start={args.n_start}, n_pool={args.n_pool}, "
          f"embedding={args.embedding}) ...")
    x_train, y_train, x_pool, _ = load_gfp_sample(
        args.n_start, args.n_pool, args.seed, args.embedding)

    results = []
    for mt in args.models:
        print(f"[ei_diag] diagnosing model={mt} (k_folds={args.k_folds}) ...")
        results.append(diagnose_model(mt, x_train, y_train, x_pool,
                                      args.k_folds, args.n_gain, args.seed))

    verdict = decide_verdict(results)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    write_report(results, verdict, {
        "n_start": args.n_start, "n_pool": args.n_pool, "embedding": args.embedding,
        "k_folds": args.k_folds, "seed": args.seed}, args.out)

    for r in results:
        print(f"[ei_diag]   {r['model']}: source={r['source']} "
              f"median_std={r['median_std']:.4g} frac_zero={r['frac_zero_std']:.3f} "
              f"ei_differs={r['ei_topk_differs_from_greedy']} tau={r['kendall_tau_greedy_vs_ei']:.3f}")
    print(f"[ei_diag] VERDICT: {verdict}  ->  {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
