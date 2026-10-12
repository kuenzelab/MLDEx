#!/usr/bin/env python3
# MLDEx - Four reviewer-requested checks that need no new campaigns
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Four reviewer-requested checks that need no new campaigns.

C.3  Complete-case exclusion. Four designed cells terminated with a numerical failure and
     are absent. The manuscript asserted this cannot matter; here it is bounded rather
     than asserted, for every marginal family the paper actually reports.

B.2  The superpopulation assumption. Every interval in this study comes from a cluster
     bootstrap that resamples whole scenarios with replacement, which treats the 192
     scenarios as a draw from a population of scenarios. They are not a draw: they are the
     complete factorial of four libraries x four initial set sizes x four batch sizes x
     three seeds, and only the seed is random. Two design-based procedures that make no
     superpopulation assumption are run against the same contrasts -- a wild cluster
     bootstrap with Rademacher weights, and an exact cluster sign-flip randomisation test
     -- so the reader can see whether the reported inference depends on the assumption.

B.3  The tuning inequality. Every regressor got 20 Optuna trials regardless of how many
     hyperparameters it has, so trials per hyperparameter runs from 20 (ridge, Gaussian
     process) to 3.3 (XGBoost). The regressor-minus-representation contrast is therefore
     measured on levels that were not equally searched. This bounds how far that could
     move the contrast, two ways: by restricting the factor to the equally-well-searched
     regressors, and by removing the entire component of the between-regressor spread that
     aligns with search-space dimensionality.

B.4  Assay noise and regression to the mean. The success threshold is 0.95 of the library
     MAXIMUM, and a maximum over noisy measurements is upward-biased, so the threshold
     inherits that bias and the target set is defined by the upper tail of an unreplicated
     assay. ProteinGym's released tables carry no replicate count or standard error, so
     the noise cannot be measured here. What can be computed without it is the inverse:
     how much noise the target set tolerates before it stops being recoverable. That is a
     property of the score distribution alone.

Reads results/derived/{runs,cycles}.parquet and Data/Protein_Gym_Datasets/*.csv.
Writes results/tables/{complete_case_bound,design_based_inference,tuning_inequality,
target_noise_fragility}.csv and the matching numbers.

Notes:
    - acquired assays; matches 22_matched_budget_spans.BUDGET
    - The four designed cells that terminated with a numerical failure (Supplementary
      Table S2).
    - search space at all and is never tuned, so it is not disadvantaged by the trial
    - allocation -- it is the one level for which "20 trials" is not a constraint.
    - C.3 complete-case bound
    - B.4 how much assay noise the target sets tolerate
"""

from __future__ import annotations

import importlib.util
import sys
import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

warnings.filterwarnings("ignore")
T = S.TABLES
DERIVED = S.ROOT / "results" / "derived"
DATA = S.ROOT / "Data" / "Protein_Gym_Datasets"
RNG = np.random.default_rng(20260805)
N_BOOT = 20000
BUDGET = 400

LOST = [
    dict(dataset="PHOT", embedding="one_hot", model="linear", n_start=500, n_gain=50),
    dict(dataset="RASK", embedding="georgiev", model="linear", n_start=1000, n_gain=100),
    dict(dataset="RASK", embedding="georgiev", model="linear", n_start=500, n_gain=100),
    dict(dataset="RASK", embedding="georgiev", model="linear", n_start=500, n_gain=50),
]

HP_DIM = {"linear": 0, "ridge": 1, "gaussian_process": 1, "elastic_net": 2, "mlp": 2,
          "svr": 3, "rf": 4, "lightgbm": 5, "xgboost": 6}
HPO_TRIALS = 20


def _load_mod(name: str):
    p = Path(__file__).resolve().parent / name
    spec = importlib.util.spec_from_file_location("_m_" + name.split("_")[0], p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod



def complete_case_bound(runs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Worst-case shift in every reported marginal from the four absent cells.

    A marginal is a success proportion k/n over the runs present in it. If m runs are
    absent, the full-data proportion is (k+x)/(n+m) for some unknown x in [0, m], and the
    largest possible displacement is max(m*k, m*(n-k)) / (n*(n+m)), which is bounded above
    by m/(n+m) whatever the successes were. That bound needs no assumption about WHY the
    cells are missing -- it holds even if the failures were maximally adversarial -- so it
    settles the question without appeal to the failures being non-random.
    
    Notes:
        - Each family is (name, grouping columns, the subset of runs it is computed on).
        - Attribute each absent cell to the marginal cells it would have entered.
        - the absent cells' levels on the remaining keys are not recorded, so charge
        - every one of them to EVERY level of those keys: strictly conservative.
        - the resolution bound the finest affected family is screened at
    """
    print("\n[C.3] complete-case bound on every reported marginal")
    lost = pd.DataFrame(LOST)
    rows = []

    greedy = runs[runs["acquisition"] == "greedy"]
    lost_greedy = lost.assign(_k=1)
    families = [
        ("library", ["dataset"], runs, lost),
        ("representation", ["embedding"], runs, lost),
        ("regressor", ["model"], runs, lost),
        ("assay batch size", ["n_gain"], runs, lost),
        ("initial set size", ["n_start"], runs, lost),
        ("library x acquisition", ["dataset", "acquisition"], runs, lost),
        ("combination (greedy)", ["embedding", "model"], greedy, lost_greedy),
        ("combination x library (greedy)", ["dataset", "embedding", "model"],
         greedy, lost_greedy),
    ]
    for name, keys, sub, ls in families:
        n = sub.groupby(keys, observed=True).size().rename("n_present")
        k = sub.groupby(keys, observed=True)["success"].sum().rename("n_success")
        have = [c for c in keys if c in ls.columns]
        if have:
            m = ls.groupby(have, observed=True).size().rename("n_absent")
            if len(have) < len(keys):
                extra = [c for c in keys if c not in have]
                lv = [sub[c].dropna().unique() for c in extra]
                m = (m.reset_index()
                       .merge(pd.DataFrame(list(product(*lv)), columns=extra), how="cross")
                       .groupby(keys, observed=True)["n_absent"].sum())
            g = pd.concat([n, k], axis=1).join(m, how="left").fillna({"n_absent": 0})
        else:
            g = pd.concat([n, k], axis=1).assign(n_absent=0)
        g = g[g["n_absent"] > 0]
        if g.empty:
            continue
        nn, kk, mm = g["n_present"].to_numpy(float), g["n_success"].to_numpy(float), \
            g["n_absent"].to_numpy(float)
        shift = np.maximum(mm * kk, mm * (nn - kk)) / (nn * (nn + mm))
        i = int(np.argmax(shift))
        rows.append({"family": name, "n_cells_affected": int(len(g)),
                     "smallest_affected_cell_n": int(nn.min()),
                     "max_absent_in_one_cell": int(mm.max()),
                     "max_shift_pp": float(100 * shift[i]),
                     "worst_cell": " / ".join(str(v) for v in np.atleast_1d(g.index[i]))})
        print(f"  {name:32s} worst shift {100 * shift[i]:6.3f} pp "
              f"(cell n={int(nn[i])}, absent={int(mm[i])})")

    out = pd.DataFrame(rows).sort_values("max_shift_pp", ascending=False)
    worst = float(out["max_shift_pp"].max())
    mac = {
        "cc_n_lost": len(LOST),
        "cc_n_designed": int(len(runs) + len(LOST)),
        "cc_worst_shift_pp": round(worst, 3),
        "cc_worst_family": str(out.iloc[0]["family"]),
        "cc_worst_cell_n": int(out.iloc[0]["smallest_affected_cell_n"]),
        "cc_factor_marginal_max_pp": round(
            float(out[out["family"].isin(
                ["library", "representation", "regressor", "assay batch size",
                 "initial set size"])]["max_shift_pp"].max()), 4),
        "cc_worst_vs_mde_ratio": None,
    }
    return out, mac



def _cluster_diffs(d: pd.DataFrame, cluster_keys: list[str], arm_col: str,
                   arm_hi: str, arm_lo: str, outcome: str) -> np.ndarray:
    """Per-cluster paired difference in success between two arms of one factor."""
    sub = d[d[arm_col].isin([arm_hi, arm_lo])]
    g = (sub.groupby(cluster_keys + [arm_col], observed=True)[outcome]
            .mean().unstack(arm_col))
    g = g.dropna()
    return (100 * (g[arm_hi] - g[arm_lo])).to_numpy(float)


def _pairs_boot(d: np.ndarray, n_boot: int = N_BOOT) -> tuple[float, float, float]:
    G = len(d)
    idx = RNG.integers(0, G, size=(n_boot, G))
    means = d[idx].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def _wild_cluster(d: np.ndarray, n_boot: int = N_BOOT) -> float:
    """Wild cluster bootstrap-t, Rademacher weights, null imposed.

    Resamples the SIGN of each cluster's residual rather than the clusters themselves, so
    it never treats the cluster set as a sample from a larger population -- the set of
    clusters is held fixed exactly as the design fixes it. p is the two-sided
    bootstrap-t p-value for the mean of the cluster-level paired differences.
    """
    G = len(d)
    t_obs = d.mean() / (d.std(ddof=1) / np.sqrt(G))
    r = d - d.mean()
    w = RNG.choice([-1.0, 1.0], size=(n_boot, G))
    y = r[None, :] * w
    t_star = y.mean(1) / (y.std(1, ddof=1) / np.sqrt(G))
    return float((np.abs(t_star) >= abs(t_obs)).mean())


def _sign_flip(d: np.ndarray, n_mc: int = 200000) -> tuple[float, bool]:
    """Cluster sign-flip randomisation test. Exact by enumeration when 2^G is small.

    Under the sharp null that the arm label does not change any cluster's outcome, the
    sign of each cluster's paired difference is exchangeable. Enumerating (or sampling)
    those 2^G reassignments gives a finite-population p-value: no superpopulation, no
    resampling of clusters, no distributional assumption.
    """
    G = len(d)
    obs = abs(d.mean())
    if G <= 20:
        signs = np.array(list(product([-1.0, 1.0], repeat=G)))
        return float((np.abs(signs @ d / G) >= obs - 1e-12).mean()), True
    w = RNG.choice([-1.0, 1.0], size=(n_mc, G))
    return float(((np.abs((w * d[None, :]).mean(1)) >= obs - 1e-12).sum() + 1)
                 / (n_mc + 1)), False


def design_based_inference(runs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """design_based_inference.
    
    Notes:
        - --- headline contrast 2: assay batch size at a matched budget
          --------------------
    """
    print("\n[B.2] design-based inference: pairs bootstrap vs wild cluster vs sign-flip")
    rows = []
    scen = ["dataset", "n_start", "n_gain", "seed"]

    def add(label, d, note):
        if len(d) < 2:
            return
        m, lo, hi = _pairs_boot(d)
        p_w = _wild_cluster(d)
        p_s, exact = _sign_flip(d)
        rows.append({"contrast": label, "n_clusters": len(d), "mean_pp": m,
                     "pairs_boot_lo": lo, "pairs_boot_hi": hi,
                     "pairs_boot_excludes_0": bool(lo > 0 or hi < 0),
                     "wild_cluster_p": p_w, "sign_flip_p": p_s,
                     "sign_flip_exact": exact, "cluster_unit": note})
        print(f"  {label:34s} G={len(d):3d}  mean={m:+7.2f} pp  "
              f"boot=[{lo:+.2f},{hi:+.2f}]  wild p={p_w:.4f}  "
              f"signflip p={p_s:.4f}{' (exact)' if exact else ''}")

    for ds in [None] + S.DATASET_ORDER:
        sub = runs if ds is None else runs[runs["dataset"] == ds]
        keys = scen if ds is None else ["n_start", "n_gain", "seed"]
        d = _cluster_diffs(sub, keys, "acquisition", "ei", "greedy", "success")
        add(f"EI - greedy ({'pooled' if ds is None else ds})", d, "scenario")

    sp = _load_mod("22_matched_budget_spans.py")
    matched = sp.build_outcomes()
    matched = matched[matched["acquisition"] != "random"]
    for ds in [None] + S.DATASET_ORDER:
        sub = matched if ds is None else matched[matched["dataset"] == ds]
        keys = (["n_start", "seed"] if ds is None else ["n_start", "seed"])
        if ds is None:
            keys = ["n_start", "seed"]
        d = _cluster_diffs(sub, keys, "n_gain", 100, 10, "success_matched")
        add(f"batch 100 - 10 at n_start+{BUDGET} "
            f"({'pooled' if ds is None else ds})", d,
            "n_start x seed" if ds is None else "n_start x seed within library")

    out = pd.DataFrame(rows)
    head = out[out["contrast"].isin(["EI - greedy (PHOT)",
                                     f"batch 100 - 10 at n_start+{BUDGET} (pooled)"])]
    agree = int(((out["pairs_boot_excludes_0"]) == (out["wild_cluster_p"] < 0.05)).sum())
    mac = {
        "db_n_contrasts": int(len(out)),
        "db_agree_boot_wild": agree,
        "db_max_wild_p_where_boot_excludes0": round(float(
            out.loc[out["pairs_boot_excludes_0"], "wild_cluster_p"].max()), 4),
        "db_max_signflip_p_where_boot_excludes0": round(float(
            out.loc[out["pairs_boot_excludes_0"], "sign_flip_p"].max()), 4),
        "db_phot_ei_wild_p": round(float(
            out.loc[out["contrast"] == "EI - greedy (PHOT)", "wild_cluster_p"].iloc[0]), 4),
        "db_phot_ei_signflip_p": round(float(
            out.loc[out["contrast"] == "EI - greedy (PHOT)", "sign_flip_p"].iloc[0]), 4),
        "db_phot_ei_clusters": int(
            out.loc[out["contrast"] == "EI - greedy (PHOT)", "n_clusters"].iloc[0]),
        "db_batch_wild_p": round(float(head.iloc[-1]["wild_cluster_p"]), 4),
        "db_batch_signflip_p": round(float(head.iloc[-1]["sign_flip_p"]), 4),
        "db_batch_clusters": int(head.iloc[-1]["n_clusters"]),
        "db_n_exact": int(out["sign_flip_exact"].sum()),
    }
    return out, mac



def tuning_inequality(runs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """How far could unequal HPO search depth move regressor - representation?

    Two bounds, neither of which needs new runs.

    (a) Restriction. Recompute the contrast with the regressor factor restricted to the
        levels that were searched at least ten trials per hyperparameter. Within that set
        the allocation is close to equal, so whatever the contrast is there is not an
        artefact of unequal search.

    (b) Removal. Regress the shrunken per-regressor effect on log(1 + search-space
        dimension) and delete the entire aligned component of the between-regressor
        spread. This is deliberately too aggressive -- search-space size is confounded
        with model capacity, so some of that component is a real difference between
        regressors, not a tuning artefact -- which makes the result a lower bound on the
        contrast rather than an estimate of it.
    """
    print("\n[B.3] bounding the tuning inequality")
    strat = _load_mod("11_stratified.py")
    sp = _load_mod("22_matched_budget_spans.py")
    inter = _load_mod("23_interaction_and_scale.py")

    matched = sp.build_outcomes()
    d0 = inter._prep(matched)
    d0["success"] = d0["success_matched"]

    trials_per_hp = {m: (HPO_TRIALS / HP_DIM[m] if HP_DIM[m] else np.inf)
                     for m in HP_DIM}
    well = sorted([m for m in HP_DIM if trials_per_hp[m] >= 10])
    thin = sorted([m for m in HP_DIM if trials_per_hp[m] < 10])
    print(f"  >=10 trials/hyperparameter: {well}")
    print(f"  < 10 trials/hyperparameter: {thin}")

    rows, mac = [], {}

    def _fit(d, keep_models=None):
        """11_stratified.fit_library, pooled, but honouring a restricted regressor set.

        fit_library rebuilds the regressor categorical from the full nine-level list, so
        filtering rows alone leaves unused categories, which the formula turns into
        all-zero design columns and a singular fit. The level list has to be restricted
        together with the rows.
        """
        import statsmodels.api as sm
        dd = (d if keep_models is None else d[d["model"].isin(keep_models)]).copy()
        models = [m for m in (["linear"] + [m for m in S.MODELS if m != "linear"])
                  if keep_models is None or m in keep_models]
        dd["representation"] = pd.Categorical(
            dd["embedding"],
            categories=["one_hot"] + [e for e in S.EMBEDDINGS if e != "one_hot"])
        dd["regressor"] = pd.Categorical(dd["model"], categories=models)
        dd["acq"] = pd.Categorical(dd["acquisition"], categories=["greedy", "ei", "random"])
        dd["ngain"] = pd.Categorical(dd["n_gain"], categories=S.N_GAIN)
        dd["nstart"] = pd.Categorical(dd["n_start"], categories=S.N_START_PRIMARY)
        dd["scenario"] = dd[["dataset", "n_start", "n_gain"]].astype(str).agg("|".join, axis=1)
        f = ("success ~ C(representation) + C(regressor) + C(acq) + C(ngain) + C(nstart)"
             " + C(dataset)")
        return sm.GEE.from_formula(f, groups=dd["scenario"], data=dd,
                                   family=sm.families.Binomial(),
                                   cov_struct=sm.cov_struct.Independence()).fit(maxiter=100)

    def sd_pp(d, keep_models=None):
        """Between-level SD of each factor on the risk-difference scale, in pp."""
        m = _fit(d, keep_models)
        X = np.asarray(m.model.exog, dtype=float)
        names = list(m.model.exog_names)
        se = m.bse.to_numpy()
        if len(X) > inter.N_STD:
            X = X[RNG.choice(len(X), inter.N_STD, replace=False)]
        draws = RNG.normal(m.params.to_numpy()[None, :], se[None, :],
                           size=(inter.N_DRAW, len(se)))
        for pre in ("C(representation)", "C(regressor)"):
            col = [i for i, k in enumerate(names) if k.startswith(pre)]
            if col:
                draws[:, col] = inter._eb_shrink(draws[:, col], se[col])
        res = {}
        for pre, lab in (("C(representation)", "representation"),
                         ("C(regressor)", "regressor")):
            col = [i for i, k in enumerate(names) if k.startswith(pre)]
            Xb = X.copy()
            Xb[:, col] = 0.0
            R = np.empty((len(col) + 1, inter.N_DRAW))
            for lo_ in range(0, inter.N_DRAW, inter.CHUNK):
                hi_ = min(lo_ + inter.CHUNK, inter.N_DRAW)
                eta0 = Xb @ draws[lo_:hi_].T
                R[0, lo_:hi_] = inter._expit(eta0).mean(0)
                for j, c in enumerate(col, start=1):
                    R[j, lo_:hi_] = inter._expit(eta0 + draws[lo_:hi_, c][None, :]).mean(0)
            res[lab] = 100 * R.std(0, ddof=1)
            res[lab + "_levels"] = R.mean(1)
            res[lab + "_names"] = ["reference"] + [names[c].split(".")[-1].strip("]")
                                                   for c in col]
        return res

    full = sd_pp(d0)
    base = np.median(full["regressor"] - full["representation"])
    blo, bhi = np.percentile(full["regressor"] - full["representation"], [2.5, 97.5])
    rows.append({"variant": "all 9 regressors (as reported)",
                 "n_regressor_levels": len(full["regressor_levels"]),
                 "sd_regressor_pp": float(np.median(full["regressor"])),
                 "sd_representation_pp": float(np.median(full["representation"])),
                 "contrast_pp": float(base), "ci_lo": float(blo), "ci_hi": float(bhi)})
    print(f"  as reported          contrast = {base:+.2f} pp [{blo:+.2f},{bhi:+.2f}]")

    restr = sd_pp(d0, keep_models=well)
    rd = restr["regressor"] - restr["representation"]
    rlo, rhi = np.percentile(rd, [2.5, 97.5])
    rows.append({"variant": f"restricted to >=10 trials/hyperparameter ({len(well)} levels)",
                 "n_regressor_levels": len(restr["regressor_levels"]),
                 "sd_regressor_pp": float(np.median(restr["regressor"])),
                 "sd_representation_pp": float(np.median(restr["representation"])),
                 "contrast_pp": float(np.median(rd)),
                 "ci_lo": float(rlo), "ci_hi": float(rhi)})
    print(f"  equally searched     contrast = {np.median(rd):+.2f} pp "
          f"[{rlo:+.2f},{rhi:+.2f}]")

    lv = full["regressor_levels"]
    nm = full["regressor_names"]
    nm = ["linear"] + [n for n in nm[1:]]
    dim = np.array([HP_DIM.get(n, np.nan) for n in nm], float)
    ok = ~np.isnan(dim)
    x = np.log1p(dim[ok])
    y = 100 * lv[ok]
    r = float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 else np.nan
    r2 = r ** 2
    sd_regr = float(np.median(full["regressor"]))
    sd_repr = float(np.median(full["representation"]))
    sd_regr_stripped = sd_regr * np.sqrt(max(0.0, 1 - r2))
    rows.append({"variant": "dimensionality-aligned component removed",
                 "n_regressor_levels": int(ok.sum()),
                 "sd_regressor_pp": sd_regr_stripped,
                 "sd_representation_pp": sd_repr,
                 "contrast_pp": sd_regr_stripped - sd_repr,
                 "ci_lo": np.nan, "ci_hi": np.nan})
    print(f"  dimensionality R^2 = {r2:.3f}; stripping it leaves "
          f"contrast = {sd_regr_stripped - sd_repr:+.2f} pp")

    mac.update({
        "tune_trials": HPO_TRIALS,
        "tune_dim_min": int(min(v for v in HP_DIM.values() if v > 0)),
        "tune_dim_max": int(max(HP_DIM.values())),
        "tune_tpd_min": round(HPO_TRIALS / max(HP_DIM.values()), 1),
        "tune_n_well": len(well),
        "tune_n_thin": len(thin),
        "tune_well_list": ", ".join(S.display(m) if hasattr(S, "display") else m
                                    for m in well),
        "tune_contrast_full": round(float(base), 2),
        "tune_contrast_restricted": round(float(np.median(rd)), 2),
        "tune_contrast_restricted_lo": round(float(rlo), 2),
        "tune_contrast_restricted_hi": round(float(rhi), 2),
        "tune_dim_r2": round(float(r2), 3),
        "tune_dim_share_pct": round(100 * float(r2), 1),
        "tune_contrast_stripped": round(float(sd_regr_stripped - sd_repr), 2),
        "tune_sd_regr": round(sd_regr, 2),
        "tune_sd_regr_stripped": round(float(sd_regr_stripped), 2),
        "tune_survives": bool((rlo > 0) and (sd_regr_stripped - sd_repr > 0)),
    })
    return pd.DataFrame(rows), mac



def target_noise_fragility() -> tuple[pd.DataFrame, dict]:
    """target_noise_fragility.
    
    Notes:
        - gap structure: how far the runner-up sits below the threshold
        - Two fragility points. "All retained" is the right question where the target
          set
        - is one to three variants and an unreasonable one where it is 78, so the second
        - uses the expected retained FRACTION and is the one quoted for dense libraries.
        - Direction of the bias: the threshold is 0.95 x a MAXIMUM, and a maximum over
          noisy
        - measurements is upward-biased, so the threshold is too. Measure the resulting
          drift
        - the sparse libraries are the ones the reviewer asks about: report the weakest
        - of their three fragility points, so the sentence quotes the worst case
    """
    print("\n[B.4] noise tolerance of the target definitions")
    files = {"GFP": "GFP.csv", "PHOT": "PHOT.csv", "RASK": "RASK.csv", "YAP1": "YAP1.csv"}
    sig_grid = [0.005, 0.01, 0.02, 0.05, 0.10]
    R = 2000
    rows, mac = [], {}
    for lib, fn in files.items():
        df = pd.read_csv(DATA / fn)
        score = "Norm_Score_1"
        ddg = df["ΔΔG"].astype(float).to_numpy()
        y = df[score].astype(float).to_numpy()
        keep = ddg <= 0.5
        y = y[keep]
        sd_lib = float(y.std(ddof=1))
        thr = 0.95 * y.max()
        tgt = np.where(y >= thr)[0]
        srt = np.sort(y)[::-1]
        gap_to_thr = float(thr - srt[len(tgt)]) if len(srt) > len(tgt) else np.nan
        argmax0 = int(np.argmax(y))
        for sig in sig_grid:
            n_t = np.empty(R); keep_all = np.empty(R); frac = np.empty(R)
            same_max = np.empty(R)
            for b0 in range(0, R, 200):
                b1 = min(b0 + 200, R)
                yp = y[None, :] + RNG.normal(0.0, sig, size=(b1 - b0, len(y)))
                hit = yp >= (0.95 * yp.max(1))[:, None]
                n_t[b0:b1] = hit.sum(1)
                keep_all[b0:b1] = hit[:, tgt].all(1)
                frac[b0:b1] = hit[:, tgt].mean(1)
                same_max[b0:b1] = (yp.argmax(1) == argmax0)
            rows.append({"library": lib, "sigma": sig,
                         "sigma_over_library_sd": sig / sd_lib,
                         "n_targets_observed": len(tgt),
                         "n_targets_mean": float(n_t.mean()),
                         "n_targets_p05": float(np.percentile(n_t, 5)),
                         "n_targets_p95": float(np.percentile(n_t, 95)),
                         "p_all_observed_targets_retained": float(keep_all.mean()),
                         "mean_frac_observed_targets_retained": float(frac.mean()),
                         "p_argmax_unchanged": float(same_max.mean())})
        mac[f"noise_sd_{S.LIBTAG[lib] if hasattr(S, 'LIBTAG') else lib}"] = round(sd_lib, 4)
        mac[f"noise_gap_{lib}"] = round(gap_to_thr, 4) if np.isfinite(gap_to_thr) else None
        sub = [r for r in rows if r["library"] == lib]
        frag = next((r["sigma"] for r in sub
                     if r["p_all_observed_targets_retained"] < 0.5), None)
        fragf = next((r["sigma"] for r in sub
                      if r["mean_frac_observed_targets_retained"] < 0.5), None)
        mac[f"noise_sigmastar_{lib}"] = frag
        mac[f"noise_sigmastar_frac_{lib}"] = fragf
        mac[f"noise_sigmastar_rel_{lib}"] = (round(frag / sd_lib, 2)
                                             if frag is not None else None)
        mac[f"noise_argmax_stable_{lib}"] = round(100 * float(
            [r for r in sub if r["sigma"] == 0.02][0]["p_argmax_unchanged"]), 1)
        mac[f"noise_frac_at2_{lib}"] = round(100 * float(
            [r for r in sub if r["sigma"] == 0.02][0]
            ["mean_frac_observed_targets_retained"]), 1)
        print(f"  {lib:5s} sd={sd_lib:.3f} targets={len(tgt)} "
              f"gap-to-threshold={gap_to_thr:.4f}  all-retained fails above "
              f"sigma={frag}  half-retained fails above sigma={fragf}")

    out = pd.DataFrame(rows)
    at = out[out["sigma"] == 0.02]
    mac.update({
        "noise_grid_max": max(sig_grid),
        "noise_R": R,
        "noise_count_drift_dir": "up" if (at["n_targets_mean"].to_numpy()
                                          > at["n_targets_observed"].to_numpy()).all()
        else ("down" if (at["n_targets_mean"].to_numpy()
                         < at["n_targets_observed"].to_numpy()).all() else "mixed"),
        "noise_phot_keep_at_pct1": round(100 * float(
            out[(out.library == "PHOT") & (out.sigma == 0.01)]
            ["p_all_observed_targets_retained"].iloc[0]), 1),
        "noise_gfp_keep_at_pct1": round(100 * float(
            out[(out.library == "GFP") & (out.sigma == 0.01)]
            ["mean_frac_observed_targets_retained"].iloc[0]), 1),
        "noise_sparse_min_sigmastar": min(
            v for k, v in mac.items()
            if k.startswith("noise_sigmastar_") and not k.startswith("noise_sigmastar_rel")
            and not k.startswith("noise_sigmastar_frac")
            and k.split("_")[-1] in ("PHOT", "YAP1", "RASK") and v is not None),
    })
    return out, mac



def main() -> int:
    runs = pd.read_parquet(DERIVED / "runs.parquet")
    runs = runs[runs["n_start"] <= S.PRIMARY_NSTART_MAX].copy()
    print(f"revision checks on {len(runs):,} runs of the balanced block")

    macros: dict = {}
    cc, m = complete_case_bound(runs); macros.update(m)
    cc.to_csv(T / "complete_case_bound.csv", index=False)

    db, m = design_based_inference(runs); macros.update(m)
    db.to_csv(T / "design_based_inference.csv", index=False)

    ti, m = tuning_inequality(runs); macros.update(m)
    ti.to_csv(T / "tuning_inequality.csv", index=False)

    nf, m = target_noise_fragility(); macros.update(m)
    nf.to_csv(T / "target_noise_fragility.csv", index=False)

    macros = {k: v for k, v in macros.items() if v is not None}
    S.write_numbers(macros, "block")
    print(f"\nwrote {len(macros)} numbers; 4 tables in {T}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
