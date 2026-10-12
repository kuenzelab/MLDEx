# MLDEx - Regressor registry — pluggable, low-n-friendly, single-threaded by default
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Regressor registry — pluggable, low-n-friendly, single-threaded by default.

Each entry is a zero-arg factory returning a fresh scikit-learn-style estimator
(fit/predict). Defaults are fast and n_jobs=1 so the parallel runner can pack one
job per core. Optional backends (XGBoost, LightGBM, CatBoost) register only if
importable. Native-uncertainty models (random forest, extra trees, Gaussian
process) are flagged in UNCERTAINTY_NATIVE for acquisition.

Add a regressor with @register_regressor("name").

Notes:
    - are benign at benchmark scale; silence to keep run logs readable.
"""
import warnings

from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor,
                              GradientBoostingRegressor, HistGradientBoostingRegressor)

warnings.filterwarnings("ignore", category=ConvergenceWarning)
from sklearn.linear_model import (LinearRegression, Ridge, Lasso, ElasticNet,
                                  BayesianRidge)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel, DotProduct
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REGRESSORS = {}
UNCERTAINTY_NATIVE = {}


def register_regressor(name, uncertainty=None):
    def deco(fn):
        REGRESSORS[name] = fn
        if uncertainty:
            UNCERTAINTY_NATIVE[name] = uncertainty
        return fn
    return deco


register_regressor("linear")(lambda: LinearRegression())
register_regressor("ridge")(lambda: Ridge(alpha=1.0))
register_regressor("lasso")(lambda: Lasso(alpha=0.01, max_iter=5000))
register_regressor("elastic_net")(lambda: ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000))
register_regressor("bayesian_ridge", uncertainty="gp")(lambda: BayesianRidge())
register_regressor("knn")(lambda: KNeighborsRegressor(n_neighbors=5, weights="distance"))
register_regressor("svr")(lambda: make_pipeline(StandardScaler(with_mean=False),
                                                SVR(C=10.0, gamma="scale")))
register_regressor("rf", uncertainty="tree")(
    lambda: RandomForestRegressor(n_estimators=100, max_depth=20, n_jobs=1, random_state=0))
register_regressor("extra_trees", uncertainty="tree")(
    lambda: ExtraTreesRegressor(n_estimators=100, max_depth=20, n_jobs=1, random_state=0))
register_regressor("gradient_boosting")(lambda: GradientBoostingRegressor(random_state=0))
register_regressor("hist_gbr")(lambda: HistGradientBoostingRegressor(random_state=0))
register_regressor("mlp")(lambda: make_pipeline(
    StandardScaler(with_mean=False),
    MLPRegressor(hidden_layer_sizes=(256, 64), max_iter=300, early_stopping=True,
                 random_state=0)))


@register_regressor("gaussian_process", uncertainty="gp")
def _gp():
    kernel = ConstantKernel(1.0) * RBF(1.0) + WhiteKernel(0.1)
    return make_pipeline(
        StandardScaler(with_mean=False),
        GaussianProcessRegressor(kernel=kernel, normalize_y=True, alpha=1e-6,
                                 n_restarts_optimizer=0, random_state=0))


try:
    from xgboost import XGBRegressor
    register_regressor("xgboost")(
        lambda: XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.1,
                             subsample=0.8, n_jobs=1, verbosity=0, random_state=0))
except Exception:  # pragma: no cover
    pass

try:
    import lightgbm as lgb
    register_regressor("lightgbm")(
        lambda: lgb.LGBMRegressor(n_estimators=300, num_leaves=31, learning_rate=0.1,
                                  n_jobs=1, verbosity=-1, random_state=0))
except Exception:  # pragma: no cover
    pass

try:
    from catboost import CatBoostRegressor
    register_regressor("catboost")(
        lambda: CatBoostRegressor(iterations=300, depth=6, learning_rate=0.1,
                                  verbose=False, random_seed=0, thread_count=1))
except Exception:  # pragma: no cover
    pass


@register_regressor("kermut", uncertainty="gp")
def _kermut():
    """Kermut-style GP for supervised VEP: composite RBF + linear kernel on (PLM)
    embeddings with native predictive uncertainty (ideal for EI/UCB acquisition).
    Approximation of Groth et al. 2024 (the published kernel adds a structure-aware
    term); O(n^3), so best for the low-n early MLDE regime."""
    kernel = (ConstantKernel(1.0) * RBF(1.0)
              + ConstantKernel(0.5) * DotProduct() + WhiteKernel(0.1))
    return make_pipeline(
        StandardScaler(with_mean=False),
        GaussianProcessRegressor(kernel=kernel, normalize_y=True, alpha=1e-6,
                                 n_restarts_optimizer=0, random_state=0))


@register_regressor("proteinnpt")
def _proteinnpt():
    """ProteinNPT (non-parametric transformer; ProteinGym supervised SOTA). It consumes
    MSA-Transformer embeddings + the protein MSA (now generatable via mldex.simulation.msa) and
    a pretrained checkpoint from the official repo. Set MLDEX_PROTEINNPT_DIR to a
    clone of OATML-Markslab/ProteinNPT (with checkpoint) to enable."""
    import os
    repo = os.environ.get("MLDEX_PROTEINNPT_DIR")
    raise RuntimeError(
        "ProteinNPT needs its repo + checkpoint. MSAs are ready (mldex.simulation.msa); "
        "clone OATML-Markslab/ProteinNPT onto NVME, download a checkpoint, and set "
        f"MLDEX_PROTEINNPT_DIR (currently {repo or 'unset'}). See src/mldex/EXTRAS.md.")


def build(name, params=None):
    est = REGRESSORS[name]()
    if params:
        try:
            est.set_params(**params)
        except Exception:
            pass
    return est
