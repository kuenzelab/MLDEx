# Fast MLDE simulation loop operating on a cached embedding matrix
# campaign engine module -> used by mldex.simulation.runner
#
# Author: Raj
# License: MIT
"""Fast MLDE simulation loop operating on a cached embedding matrix.

Speed choices vs the original benchmark: no per-cycle re-encoding (works on the
cached X), fast fixed hyperparameters by default (optional light periodic HPO),
single-thread estimators. Uncertainty for EI/UCB/Thompson comes from native tree
variance or a small bootstrap ensemble, so acquisition is non-degenerate.

Notes:
    - cap on bootstrap ensemble size for point-estimator uncertainty
"""
from dataclasses import dataclass, asdict, field

import os
import time

import hashlib as _hashlib
import numpy as np

from . import regressors as R
from .acquisition import ACQUISITIONS
from .metrics import ndcg_at_k, top_k_recall, spearman


@dataclass
class MLDEConfig:
    """MLDEConfig.
    
    Notes:
        - "ddg" (most stable) | "random"
        - bootstrap size when std is needed and model isn't tree-native
        - 0 = fixed defaults (fast); else Optuna HPO at cycle 1 & every N cycles
        - CV folds for the HPO objective (mean fold Spearman)
    """
    n_start: int = 100
    n_gain: int = 20
    seed: int = 42
    acquisition: str = "greedy"
    model: str = "rf"
    n_cycles: int = 40
    r_top: float = 0.95
    delta_excl: float = 999.0
    start: str = "ddg"          # stable-sorted stability stratum; "ddg_unstable" reproduces the published corpus, "random" seeds uniformly
    n_cancel: int = 10
    ensemble_k: int = 3
    hpo_every: int = 0
    hpo_mode: str = "per_search_space"   # "per_search_space" (equalised) | "flat" (legacy)
    hpo_trials: int = 20                 # used only when hpo_mode == "flat"
    hpo_trials_per_hyperparameter: int = 10
    hpo_trials_min: int = 20
    hpo_cv: int = 3
    global_seed: int | None = 20260806


def _needs_std(acq):
    return acq in ("ei", "ucb", "thompson")


def _uncertainty_source(model_name, acq):
    """How the per-candidate std fed to EI/UCB/Thompson is obtained — for audit.
    'none' for greedy/random; 'native_gp' for models with a posterior std
    (gaussian_process, bayesian_ridge, kermut); 'native_tree' for tree variance
    (rf, extra_trees); 'bootstrap' for point-estimators (B<=10). Never degrades
    silently to greedy."""
    if not _needs_std(acq):
        return "none"
    unc = R.UNCERTAINTY_NATIVE.get(model_name)
    return {"gp": "native_gp", "tree": "native_tree"}.get(unc, "bootstrap")


def _native_std(m, Xpool):
    """Posterior mean+std from an estimator (or pipeline) whose final step
    supports predict(return_std=True): BayesianRidge / GaussianProcessRegressor."""
    from sklearn.pipeline import Pipeline
    if isinstance(m, Pipeline):
        Xt = Xpool
        for _name, step in m.steps[:-1]:
            Xt = step.transform(Xt)
        mean, std = m.steps[-1][1].predict(Xt, return_std=True)
    else:
        mean, std = m.predict(Xpool, return_std=True)
    return np.asarray(mean, float), np.asarray(std, float)


_BOOTSTRAP_MAX = 10


def _fit_predict(model_name, Xtr, ytr, Xpool, need_std, rng, k, params=None):
    """_fit_predict.
    
    Notes:
        - native per-tree variance
        - native posterior std
        - bootstrap ensemble ONLY for point-estimators; B capped at _BOOTSTRAP_MAX
    """
    if not need_std:
        m = R.build(model_name, params)
        m.fit(Xtr, ytr)
        return np.asarray(m.predict(Xpool), float), np.zeros(len(Xpool))
    unc = R.UNCERTAINTY_NATIVE.get(model_name)
    if unc == "tree":
        m = R.build(model_name, params)
        m.fit(Xtr, ytr)
        per = np.stack([t.predict(Xpool) for t in m.estimators_])
        return per.mean(0), per.std(0)
    if unc == "gp":
        m = R.build(model_name, params)
        m.fit(Xtr, ytr)
        return _native_std(m, Xpool)
    B = min(max(2, k), _BOOTSTRAP_MAX)
    preds, n = [], len(Xtr)
    for _ in range(B):
        idx = rng.integers(0, n, n)
        m = R.build(model_name, params)
        m.fit(Xtr[idx], ytr[idx])
        preds.append(m.predict(Xpool))
    per = np.stack(preds)
    return per.mean(0), per.std(0)


def _select_start(y, ddg, cfg, rng, target):
    """_select_start.
    
    Draw the initial training set from the most stable stratum of the eligible library.

    THE SORT IS STABLE, AND THAT IS A DELIBERATE CHANGE FROM THE PUBLISHED CORPUS.

    The ddG column is a placeholder zero for most variants -- 59% of GFP's seed pool, 99.8%
    of PHOT's -- so the head of this sort is overwhelmingly tied, and which tied variants
    enter the pool is decided by the sorting algorithm rather than by the data. The
    published corpus used numpy's default introsort, which is not stable, and the
    consequence was measured rather than assumed: holding the rule fixed and varying only
    the sort kind leaves the pool maximum unchanged on GFP, RASK and PHOT and moves it from
    0.791 to 0.199 of the library maximum on YAP1, a factor of four. Re-running the released
    selection on a different numpy build reproduced 2 of 54 (library, n_start, seed) cells.

    A campaign whose starting set depends on the build is not reproducible, so `ddg` now
    breaks ties by library row order. The old behaviour remains reachable as
    `ddg_unstable`, because reproducing the published corpus requires it -- it is a legacy
    level, not a supported one.

    Measured cost of the change, on YAP1 across 1,152 paired runs: overall success moves
    -2.1 pp (95% CI -6.6 to +2.3), greedy -8.3 pp (-14.2 to -2.4) and expected improvement
    +4.2 pp (-2.4 to +10.8). The direction is expected, since the stable sort seeds from a
    worse pool and greedy is the policy that exploits the best score it has seen.
    """
    elig = np.where(y < target)[0]
    if len(elig) < cfg.n_start:
        elig = np.arange(len(y))
    if cfg.start in ("ddg", "ddg_unstable"):
        kind = "quicksort" if cfg.start == "ddg_unstable" else "stable"
        order = elig[np.argsort(ddg[elig], kind=kind)]
        cut = max(cfg.n_start, int(0.3 * len(order)) + 1)
        pool = order[:cut]
        return rng.choice(pool, size=min(cfg.n_start, len(pool)), replace=False)
    return rng.choice(elig, size=min(cfg.n_start, len(elig)), replace=False)


def _resolve_trials(cfg, model: str) -> int:
    """Optuna trials for this run, under the configured tuning protocol.

    `per_search_space` is the pre-registered default (preregistration.md 3.3): the
    allocation scales with the number of hyperparameters the model actually tunes, so the
    levels of the regressor factor are searched equally. `flat` reproduces the published
    corpus, where every regressor got the same 20 trials regardless of search-space size and
    trials per hyperparameter therefore ran from 20 down to 3.3.

    This is the point at which the pre-registration became executable rather than declared:
    the protocol was fixed in config and in the pre-registration while the code still used a
    flat 20, so a launch would have reproduced the exact inequality the document says it
    removes.
    """
    if getattr(cfg, "hpo_mode", "flat") != "per_search_space":
        return int(cfg.hpo_trials)
    from .hpo import trials_for
    return trials_for(model,
                      per_hyperparameter=int(cfg.hpo_trials_per_hyperparameter),
                      minimum=int(cfg.hpo_trials_min))


def _seed_everything(seed: int) -> None:
    """Seed every global RNG a run can reach, so a campaign is reproducible by seed.

    The published corpus set no global seed. Its per-run generator was seeded, but the
    regressors, the HPO sampler and any library reaching for numpy's legacy global state
    were not, so re-executing a run did not reproduce it and the log rather than the code
    was the primary artefact. Seeding here makes the run a function of (config, seed).
    """
    import random as _random
    _random.seed(seed)
    np.random.seed(seed % (2 ** 32 - 1))
    os.environ.setdefault("PYTHONHASHSEED", str(seed))


def run_mlde(X, y, ddg, cfg: MLDEConfig):
    """Run one MLDE simulation; return a result dict (+ per-cycle trajectory).
    
    Notes:
        - apply ddG filter (library). Target and ALL sampling come from the SAME
        - (post-filter) library, so the success threshold is always reachable — never
        - B1: record WHICH variants were drawn, not merely how many. The draw depends on
          the
        - library's row order, which depends on the sort used to build the seed pool,
          which is
        - not portable across BLAS/numpy builds. A digest of the drawn post-filter
          indices makes
        - a run reproducible by identity: if the same (library, n_start, seed) yields a
          different
        - digest on another machine, the environment moved the draw and no downstream
          number
        - from that run is comparable. Cheap, 16 hex chars, one per run.
        - Checked at each cycle boundary so an intractable run (e.g. GP at large n,
        - it for hours/days. A method that cannot converge within the budget
          legitimately
        - fails the MLDE "few cycles" goal, so a partial timeout result is meaningful.
        - periodic HPO: tune at cycle 1 and every cfg.hpo_every cycles, reuse between
        - enrich this cycle's record so the best-so-far curve is fully
    """
    if cfg.global_seed is not None:
        _seed_everything(cfg.global_seed + int(cfg.seed))
    rng = np.random.default_rng(cfg.seed)
    keep = np.where(ddg <= cfg.delta_excl)[0]
    if len(keep) < len(ddg):
        X, y, ddg = X[keep], y[keep], ddg[keep]
    library_max = float(y.max()) if len(y) else float("nan")
    n_library = int(len(y))
    target = cfg.r_top * library_max
    assert target <= library_max + 1e-9, "target must be reachable within the sampled library"
    audit = {"uncertainty_source": _uncertainty_source(cfg.model, cfg.acquisition),
             "library_max": library_max, "n_library": n_library}

    if len(y) <= cfg.n_start + 1:
        return {"success": False, "cycles": 0, "best_score": library_max,
                "target": target, "status": "library_too_small", "trajectory": [], **audit}

    train = list(_select_start(y, ddg, cfg, rng, target))
    _si = np.sort(np.asarray(train, dtype=np.int64))
    audit["start_digest"] = _hashlib.sha1(_si.tobytes()).hexdigest()[:16]
    audit["start_best"] = float(y[train].max())
    audit["start_idx_head"] = ",".join(str(int(i)) for i in _si[:8])
    in_train = np.zeros(len(y), bool); in_train[train] = True
    best_known = float(y[train].max())
    acq = ACQUISITIONS[cfg.acquisition]
    need_std = _needs_std(cfg.acquisition)
    traj, success, since_improve = [], False, 0
    exit_reason = "max_cycles"
    hpo_params = {}

    _t0 = time.time()
    _timeout_s = float(os.environ.get("FASTBENCH_RUN_TIMEOUT_S", "0") or 0)

    for cycle in range(1, cfg.n_cycles + 1):
        if _timeout_s and (time.time() - _t0) > _timeout_s:
            exit_reason = "timeout"
            break
        pool = np.where(~in_train)[0]
        if len(pool) == 0:
            exit_reason = "pool_exhausted"
            break
        Xtr, ytr = X[train], y[train]
        if cfg.hpo_every > 0 and (cycle - 1) % cfg.hpo_every == 0:
            from .hpo import tune
            hpo_params = tune(cfg.model, Xtr, ytr, seed=cfg.seed,
                              n_trials=_resolve_trials(cfg, cfg.model), cv=cfg.hpo_cv)
        mean, std = _fit_predict(cfg.model, Xtr, ytr, X[pool], need_std, rng,
                                 cfg.ensemble_k, params=hpo_params)
        yt_pool = y[pool]
        traj.append({
            "cycle": cycle, "n_remaining": int(len(pool)),
            "best_known_before": best_known,
            "ndcg_at_10": ndcg_at_k(yt_pool, mean, 10),
            "ndcg_at_50": ndcg_at_k(yt_pool, mean, 50),
            "top_10_recall": top_k_recall(yt_pool, mean, 10),
            "pool_spearman": spearman(yt_pool, mean),
            "best_true_remaining": float(yt_pool.max()),
            "normalized_regret": target - best_known,
        })
        sel_local = acq(cfg.n_gain, mean, std, best_known, X[pool], rng)
        sel = pool[np.asarray(sel_local, int)]
        batch_best = float(y[sel].max())
        if batch_best > best_known:
            best_known = batch_best
            since_improve = 0
        else:
            since_improve += 1
        traj[-1]["batch_best"] = batch_best
        traj[-1]["best_known_after"] = best_known
        in_train[sel] = True
        train = list(np.where(in_train)[0])
        if best_known >= target:
            success = True
            exit_reason = "success"
            break
        if since_improve >= cfg.n_cancel:
            exit_reason = "plateau"
            break

    status = "success" if success else exit_reason
    return {"success": bool(success), "cycles": cycle, "best_score": best_known,
            "target": target, "status": status, "trajectory": traj, **audit}
