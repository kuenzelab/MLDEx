# MLDEx - Periodic hyperparameter optimisation for the mldex MLDE loop
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Periodic hyperparameter optimisation for the mldex MLDE loop.

The original benchmark ran a 25-trial Optuna search *every cycle* — proper tuning
but the dominant cost. mldex's default is fixed hyperparameters (fast, but
under-tuned). This module restores real Optuna tuning on a **periodic** schedule
(`MLDEConfig.hpo_every`): tune at cycle 1 and every N cycles, reuse the winning
params in between. That keeps most of the speed while giving the paper properly
tuned models.

`tune(model, X, y, seed, n_trials, cv)` returns a params dict suitable for
`regressors.build(model, params)` (pipeline steps are addressed with the
`<step>__<param>` convention). Models without a registered search space, or an
environment without optuna, return `{}` (fixed defaults) — never an error.

Notes:
    - Each entry maps a trial to a params dict passed to regressors.build(model,
      params).
"""
import numpy as np
from sklearn.model_selection import KFold

from . import regressors as R
from .metrics import spearman

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    _HAVE_OPTUNA = True
except Exception:  # pragma: no cover
    _HAVE_OPTUNA = False


def _sp_ridge(t):
    return {"alpha": t.suggest_float("alpha", 1e-3, 1e2, log=True)}


def _sp_lasso(t):
    return {"alpha": t.suggest_float("alpha", 1e-4, 1e0, log=True)}


def _sp_elastic_net(t):
    return {"alpha": t.suggest_float("alpha", 1e-4, 1e0, log=True),
            "l1_ratio": t.suggest_float("l1_ratio", 0.05, 0.95)}


def _sp_svr(t):
    return {"svr__C": t.suggest_float("C", 1e-1, 1e3, log=True),
            "svr__epsilon": t.suggest_float("epsilon", 1e-3, 3e-1, log=True),
            "svr__gamma": t.suggest_categorical("gamma", ["scale", "auto"])}


def _sp_knn(t):
    return {"n_neighbors": t.suggest_int("n_neighbors", 3, 25),
            "weights": t.suggest_categorical("weights", ["uniform", "distance"])}


def _sp_forest(t):
    return {"n_estimators": t.suggest_int("n_estimators", 100, 400, step=50),
            "max_depth": t.suggest_int("max_depth", 5, 40),
            "max_features": t.suggest_categorical("max_features", ["sqrt", "log2", 1.0]),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 5)}


def _sp_hist_gbr(t):
    return {"learning_rate": t.suggest_float("learning_rate", 2e-2, 3e-1, log=True),
            "max_leaf_nodes": t.suggest_int("max_leaf_nodes", 15, 63),
            "l2_regularization": t.suggest_float("l2_regularization", 1e-3, 1e1, log=True),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 10, 40)}


def _sp_gbr(t):
    return {"n_estimators": t.suggest_int("n_estimators", 100, 400, step=50),
            "learning_rate": t.suggest_float("learning_rate", 2e-2, 3e-1, log=True),
            "max_depth": t.suggest_int("max_depth", 2, 5),
            "subsample": t.suggest_float("subsample", 0.6, 1.0)}


def _sp_mlp(t):
    return {"mlpregressor__alpha": t.suggest_float("alpha", 1e-6, 1e-1, log=True),
            "mlpregressor__learning_rate_init":
                t.suggest_float("lr_init", 1e-4, 1e-2, log=True)}


def _sp_gp(t):
    return {"gaussianprocessregressor__alpha":
            t.suggest_float("alpha", 1e-8, 1e-1, log=True)}


def _sp_xgb(t):
    return {"n_estimators": t.suggest_int("n_estimators", 100, 500, step=50),
            "max_depth": t.suggest_int("max_depth", 3, 8),
            "learning_rate": t.suggest_float("learning_rate", 2e-2, 3e-1, log=True),
            "subsample": t.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": t.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 1e1, log=True)}


def _sp_lgbm(t):
    return {"n_estimators": t.suggest_int("n_estimators", 100, 500, step=50),
            "num_leaves": t.suggest_int("num_leaves", 15, 127),
            "learning_rate": t.suggest_float("learning_rate", 2e-2, 3e-1, log=True),
            "subsample": t.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": t.suggest_float("colsample_bytree", 0.6, 1.0)}


def _sp_catboost(t):
    return {"depth": t.suggest_int("depth", 4, 8),
            "learning_rate": t.suggest_float("learning_rate", 2e-2, 3e-1, log=True),
            "iterations": t.suggest_int("iterations", 200, 600, step=100)}


SEARCH_SPACES = {
    "ridge": _sp_ridge, "lasso": _sp_lasso, "elastic_net": _sp_elastic_net,
    "svr": _sp_svr, "knn": _sp_knn, "rf": _sp_forest, "extra_trees": _sp_forest,
    "hist_gbr": _sp_hist_gbr, "gradient_boosting": _sp_gbr, "mlp": _sp_mlp,
    "gaussian_process": _sp_gp, "kermut": _sp_gp,
    "xgboost": _sp_xgb, "lightgbm": _sp_lgbm, "catboost": _sp_catboost,
}


def has_space(model):
    return model in SEARCH_SPACES


class _CountingTrial:
    """A stand-in trial that records how many hyperparameters a search space asks for."""

    def __init__(self):
        self.n = 0

    def _count(self, *a, **k):
        self.n += 1
        return 0

    suggest_float = suggest_int = suggest_categorical = _count

    def suggest_float(self, name, low, high, **k):      # noqa: F811
        self.n += 1
        return float(low)

    def suggest_int(self, name, low, high, **k):        # noqa: F811
        self.n += 1
        return int(low)

    def suggest_categorical(self, name, choices, **k):  # noqa: F811
        self.n += 1
        return choices[0]


def n_hyperparameters(model: str) -> int:
    """How many hyperparameters `model`'s search space tunes.

    Derived by running the space against a counting stub rather than read from a table.
    A hand-maintained count is a second source of truth that drifts the moment a search
    space gains a parameter, and the whole point of the equalised protocol is that the
    allocation tracks the space. config/regressors.yaml documents the numbers and a test
    asserts it agrees with this function.
    """
    if not has_space(model):
        return 0
    stub = _CountingTrial()
    try:
        SEARCH_SPACES[model](stub)
    except Exception:
        return 0
    return stub.n


def trials_for(model: str, per_hyperparameter: int = 10, minimum: int = 20) -> int:
    """Optuna trials for `model` under the equalised protocol.

    The published corpus gave every regressor 20 trials whatever the size of its search
    space, so trials per hyperparameter ran from 20 (ridge, GP) down to 3.3 (XGBoost) and
    the levels of the regressor factor were NOT equally searched. Unequal search ADDS spread
    between levels, which inflates the between-regressor standard deviation -- the direction
    that manufactures the regressor-versus-representation contrast rather than obscuring it.
    Bounded in the published study at +2.39 pp restricted to the equally-searched regressors
    and +2.55 pp with the dimensionality component removed, against +3.86 pp as reported.

    max(minimum, per_hyperparameter x n) so a one-parameter space is not starved and a
    six-parameter one is not favoured. `linear` has no space and is never tuned, so the
    allocation was never unequal for it.
    """
    n = n_hyperparameters(model)
    return 0 if n == 0 else max(minimum, per_hyperparameter * n)


def _cv_spearman(model, params, X, y, cv, seed):
    """Mean fold Spearman of a candidate config (ranking-relevant for MLDE)."""
    kf = KFold(n_splits=cv, shuffle=True, random_state=seed)
    scores = []
    for tr, va in kf.split(X):
        est = R.build(model, params)
        est.fit(X[tr], y[tr])
        rho = spearman(y[va], np.asarray(est.predict(X[va]), float))
        scores.append(rho if np.isfinite(rho) else -1.0)
    return float(np.mean(scores)) if scores else -1.0


def tune(model, X, y, seed=0, n_trials=20, cv=3):
    """Return best params for `model` via Optuna CV search, or {} to keep defaults.

    Returns {} when: optuna is unavailable, the model has no search space, or the
    training set is too small to cross-validate — the caller then uses fixed defaults.
    """
    if not (_HAVE_OPTUNA and has_space(model)):
        return {}
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    if len(y) < max(2 * cv, 6):
        return {}
    space = SEARCH_SPACES[model]

    def objective(trial):
        params = space(trial)
        try:
            return _cv_spearman(model, params, X, y, cv, seed)
        except Exception:
            return -1.0

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = study.best_trial
    fixed = optuna.trial.FixedTrial(best.params)
    try:
        return space(fixed)
    except Exception:
        return {}
