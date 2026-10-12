# MLDEx - Acquisition registry — selects the n_gain candidates to reveal each cycle
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Acquisition registry — selects the n_gain candidates to reveal each cycle.

Each entry is ``select(n_gain, mean, std, y_best, X_pool, rng) -> list[int]``
returning pool indices. Uncertainty-aware policies (EI, UCB, Thompson) use the
per-candidate std supplied by the model; greedy/random ignore it.

Add a policy with @register_acquisition("name").
"""
import numpy as np
from scipy.stats import norm

ACQUISITIONS = {}


def register_acquisition(name):
    def deco(fn):
        ACQUISITIONS[name] = fn
        return fn
    return deco


def _topk(scores, k):
    k = min(k, len(scores))
    return list(np.argsort(-np.asarray(scores))[:k])


@register_acquisition("greedy")
def _greedy(n_gain, mean, std, y_best, X_pool, rng):
    return _topk(mean, n_gain)


@register_acquisition("random")
def _random(n_gain, mean, std, y_best, X_pool, rng):
    idx = np.arange(len(mean))
    rng.shuffle(idx)
    return list(idx[:min(n_gain, len(idx))])


@register_acquisition("eps_greedy")
def _eps_greedy(n_gain, mean, std, y_best, X_pool, rng, eps=0.1):
    """Greedy on a (1-eps) fraction of the batch, uniform on the rest.

    The control for the acquisition result: it injects exploration while
    consuming NO uncertainty estimate at all, so it separates "calibrated
    uncertainty helps where targets are sparse" from "any perturbation of a
    wrong ranking helps". UCB and Thompson cannot do this -- they read the same
    std that EI does.
    """
    n_gain = min(n_gain, len(mean))
    n_rand = int(rng.binomial(n_gain, eps))
    n_exploit = n_gain - n_rand
    chosen = _topk(mean, n_exploit)
    if n_rand:
        rest = np.setdiff1d(np.arange(len(mean)), np.asarray(chosen, int),
                            assume_unique=False)
        if len(rest):
            chosen = chosen + list(rng.choice(rest, size=min(n_rand, len(rest)),
                                              replace=False))
    return list(chosen)


@register_acquisition("ucb")
def _ucb(n_gain, mean, std, y_best, X_pool, rng, kappa=1.5):
    return _topk(np.asarray(mean) + kappa * np.asarray(std), n_gain)


@register_acquisition("ei")
def _ei(n_gain, mean, std, y_best, X_pool, rng, xi=0.01):
    mean = np.asarray(mean, float)
    std = np.asarray(std, float)
    improve = mean - y_best - xi
    z = np.divide(improve, std, out=np.zeros_like(improve), where=std > 0)
    ei = improve * norm.cdf(z) + std * norm.pdf(z)
    ei[std <= 0] = 0.0
    return _topk(ei, n_gain)


@register_acquisition("thompson")
def _thompson(n_gain, mean, std, y_best, X_pool, rng):
    samples = rng.normal(np.asarray(mean, float), np.maximum(np.asarray(std, float), 1e-9))
    return _topk(samples, n_gain)


@register_acquisition("greedy_diverse")
def _greedy_diverse(n_gain, mean, std, y_best, X_pool, rng, pool_factor=5):
    """Exploit + explore: take a high-mean shortlist, then farthest-point-sample
    it for batch diversity (decorrelates the acquired batch)."""
    mean = np.asarray(mean, float)
    shortlist = _topk(mean, min(len(mean), n_gain * pool_factor))
    if X_pool is None or len(shortlist) <= n_gain:
        return shortlist[:n_gain]
    # Index FIRST, then materialise. X_pool may be a lazy _PoolView over a memmap, where
    # np.asarray(X_pool) would defeat the point and pull every pooled row into RAM; the
    # shortlist is n_gain * pool_factor rows, so this stays small either way.
    X = np.asarray(X_pool[shortlist])
    chosen = [0]
    while len(chosen) < min(n_gain, len(shortlist)):
        d = np.min(np.linalg.norm(X[:, None, :] - X[chosen][None, :, :], axis=2), axis=1)
        for c in chosen:
            d[c] = -1
        chosen.append(int(np.argmax(d)))
    return [shortlist[i] for i in chosen]
