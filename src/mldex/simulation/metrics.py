# MLDEx - Ranking-aware metrics for MLDE evaluation (self-contained)
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Ranking-aware metrics for MLDE evaluation (self-contained).

Convention: every function takes (y_true, y_pred). Items are ranked by y_pred
descending; ties broken deterministically by y_true desc then index. k is
clamped to len(y_true).
"""
import numpy as np
from scipy.stats import rankdata


def _order(y_true, y_pred):
    yt = np.asarray(y_true, float)
    yp = np.asarray(y_pred, float)
    return sorted(range(len(yp)), key=lambda i: (-yp[i], -yt[i], i))


def spearman(y_true, y_pred):
    yt = np.asarray(y_true, float)
    yp = np.asarray(y_pred, float)
    if len(yt) < 2:
        return float("nan")
    a, b = rankdata(yt), rankdata(yp)
    da, db = a - a.mean(), b - b.mean()
    den = np.sqrt((da**2).sum() * (db**2).sum())
    return float(da.dot(db) / den) if den > 1e-12 else float("nan")


def ndcg_at_k(y_true, y_pred, k):
    yt = np.asarray(y_true, float)
    n = len(yt)
    if n == 0:
        return float("nan")
    k = int(min(k, n))
    order = _order(yt, y_pred)[:k]
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float((yt[order] * disc).sum())
    idcg = float((np.sort(yt)[::-1][:k] * disc).sum())
    return dcg / idcg if idcg > 0 else float("nan")


def top_k_recall(y_true, y_pred, k):
    yt = np.asarray(y_true, float)
    n = len(yt)
    if n == 0:
        return float("nan")
    k = int(min(k, n))
    true_top = set(sorted(range(n), key=lambda i: (-yt[i], i))[:k])
    pred_top = set(_order(yt, y_pred)[:k])
    return len(true_top & pred_top) / k


def top_percent_enrichment(y_true, y_pred, pct):
    yt = np.asarray(y_true, float)
    yp = np.asarray(y_pred, float)
    n = len(yt)
    k = max(1, int(round(n * pct / 100.0)))
    hits = len(set(np.argsort(-yp)[:k]) & set(np.argsort(-yt)[:k]))
    return float(hits * n / (k * k))
