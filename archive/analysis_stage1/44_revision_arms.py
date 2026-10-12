#!/usr/bin/env python3
# MLDEx - The three new arms, plus two checks that needed doing rather than asserting
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""The three new arms, plus two checks that needed doing rather than asserting.

F.3  Library difficulty ordering. The ordering used throughout was an equal-weight average
     over three acquisition policies, one of which is a uniformly random null control. A
     null control's success rate is essentially the target density, so including it makes
     the ordering partly a restatement of density. The guided-only ordering is computed
     here and the two are compared, because they disagree.

E.6  Colour accessibility. The Methods assert that every figure uses Okabe--Ito and is
     readable in greyscale and under deuteranopia and protanopia. That is checked here on
     the actual palettes the figure code assigns, by simulating both dichromacies and
     measuring the smallest pairwise separation any reader has to resolve.

D.1  epsilon-greedy control  (mldex_rev_acq.csv)
D.2  unfiltered PHOT arm     (mldex_rev_phot.csv)
C.2  YAP1 seed-pool sort     (mldex_rev_yap1.csv)

The three arm sections are skipped with a notice when their CSV is absent, so this script
runs before the campaigns finish and again after.

Notes:
    - C.2 YAP1 seed-pool sort
"""

from __future__ import annotations

import sys
import warnings
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

warnings.filterwarnings("ignore")
T = S.TABLES
DERIVED = S.ROOT / "results" / "derived"
ARMS = S.ROOT / "mldex" / "results"
RNG = np.random.default_rng(20260806)
N_BOOT = 20000



def difficulty_orderings(runs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """difficulty_orderings.
    
    Notes:
        - Does the null arm track density? That is the mechanism by which including it
          makes
        - the pooled ordering look like a density ordering.
    """
    print("\n[F.3] library difficulty under three orderings")
    tgt = {"GFP": 78, "YAP1": 2, "RASK": 3, "PHOT": 1}
    rows = []
    for ds, g in runs.groupby("dataset"):
        rows.append({
            "library": ds,
            "success_all_policies": 100 * g["success"].mean(),
            "success_greedy": 100 * g.loc[g.acquisition == "greedy", "success"].mean(),
            "success_guided": 100 * g.loc[g.acquisition != "random", "success"].mean(),
            "success_random": 100 * g.loc[g.acquisition == "random", "success"].mean(),
            "targets_post_filter": tgt[ds],
            "library_size": int(g["n_library"].max()),
        })
    out = pd.DataFrame(rows)
    out["density_per_1e5"] = 1e5 * out["targets_post_filter"] / out["library_size"]
    order = lambda c: list(out.sort_values(c, ascending=False)["library"])
    o_all, o_greedy, o_guided = order("success_all_policies"), order("success_greedy"), \
        order("success_guided")
    o_dens, o_rand = order("density_per_1e5"), order("success_random")
    print(f"  all three policies : {' > '.join(o_all)}")
    print(f"  greedy only        : {' > '.join(o_greedy)}")
    print(f"  guided only        : {' > '.join(o_guided)}")
    print(f"  random null only   : {' > '.join(o_rand)}")
    print(f"  target density     : {' > '.join(o_dens)}")

    rho_rand = float(pd.Series(out["success_random"]).corr(
        pd.Series(out["density_per_1e5"]), method="spearman"))
    rho_greedy = float(pd.Series(out["success_greedy"]).corr(
        pd.Series(out["density_per_1e5"]), method="spearman"))
    mac = {
        "diff_order_all": " > ".join(o_all),
        "diff_order_greedy": " > ".join(o_greedy),
        "diff_order_guided": " > ".join(o_guided),
        "diff_order_density": " > ".join(o_dens),
        "diff_order_random": " > ".join(o_rand),
        "diff_orders_agree": bool(o_all == o_greedy),
        "diff_rho_random_density": round(rho_rand, 3),
        "diff_rho_greedy_density": round(rho_greedy, 3),
    }
    for _, r in out.iterrows():
        tag = {"GFP": "GFP", "PHOT": "PHOT", "RASK": "RASK", "YAP1": "YAPone"}[r["library"]]
        mac[f"diff_greedy_{tag}"] = round(float(r["success_greedy"]), 1)
        mac[f"diff_guided_{tag}"] = round(float(r["success_guided"]), 1)
    return out, mac



_CVD = {
    "deuteranopia": np.array([[0.367322, 0.860646, -0.227968],
                              [0.280085, 0.672501, 0.047413],
                              [-0.011820, 0.042940, 0.968881]]),
    "protanopia": np.array([[0.152286, 1.052583, -0.204868],
                            [0.114503, 0.786281, 0.099216],
                            [-0.003882, -0.048116, 1.051998]]),
}


def _hex_to_lin(h):
    c = np.array([int(h.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _lin_to_lab(rgb_lin):
    M = np.array([[0.4124, 0.3576, 0.1805],
                  [0.2126, 0.7152, 0.0722],
                  [0.0193, 0.1192, 0.9505]])
    xyz = M @ np.clip(rgb_lin, 0, 1) / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def _luminance(rgb_lin):
    return float(0.2126 * rgb_lin[0] + 0.7152 * rgb_lin[1] + 0.0722 * rgb_lin[2])


def colour_audit() -> tuple[pd.DataFrame, dict]:
    """Smallest pairwise separation a reader must resolve, per figure and per vision type.

    Two separations matter and they are not the same. Delta-E is the perceptual distance
    between two colours; a greyscale reader has only luminance, so the second column is the
    absolute difference in relative luminance. A palette can pass one and fail the other.
    
    Notes:
        - What else, besides hue, tells the categories apart. A palette whose minimum
        - luminance gap is small is only a defect where hue is the ONLY channel.
    """
    print("\n[E.6] colour accessibility, measured on the assigned palettes")
    ok = set(v.lower() for v in S.OKABE_ITO.values())
    figures = {
        "Fig 1 design (libraries)": (S.DATASET_COLOR, "separate panel per library"),
        "Fig 2 stratified (effect families)": (S.EFFECT_FAMILY_COLOR, "row position"),
        "Fig 4 batch (libraries)": (S.DATASET_COLOR, "axis position"),
        "Fig 5 acquisition (policies)": (S.ACQ_COLOR, "axis position; capped dotted "
                                         "interval on the null arm"),
        "Fig 6 pooling (representation families)": (S.FAMILY_COLOR, "axis position"),
        "Fig 7 cost (representation families)": (S.FAMILY_COLOR, "marker shape"),
    }
    rows = []
    for name, (cmap, redundant) in figures.items():
        hexes = {k: v for k, v in cmap.items()}
        non_ok = [f"{k}={v}" for k, v in hexes.items() if v.lower() not in ok]
        lin = {k: _hex_to_lin(v) for k, v in hexes.items()}
        rec = {"figure": name, "n_colours": len(hexes),
               "non_okabe_ito": "; ".join(non_ok) if non_ok else "none",
               "second_channel": redundant}
        for vis in ("normal", "deuteranopia", "protanopia"):
            M = _CVD.get(vis)
            lab = {k: _lin_to_lab(v if M is None else M @ v) for k, v in lin.items()}
            d = [np.linalg.norm(lab[a] - lab[b]) for a, b in combinations(lab, 2)]
            rec[f"min_deltaE_{vis}"] = float(min(d))
        lum = {k: _luminance(v) for k, v in lin.items()}
        rec["min_luminance_gap"] = float(min(abs(lum[a] - lum[b])
                                             for a, b in combinations(lum, 2)))
        rows.append(rec)
        print(f"  {name:42s} n={len(hexes)}  dE normal={rec['min_deltaE_normal']:5.1f}  "
              f"deut={rec['min_deltaE_deuteranopia']:5.1f}  "
              f"prot={rec['min_deltaE_protanopia']:5.1f}  "
              f"luminance gap={rec['min_luminance_gap']:.3f}"
              f"{'   [non-Okabe-Ito: ' + rec['non_okabe_ito'] + ']' if non_ok else ''}")
    out = pd.DataFrame(rows)
    mac = {
        "cvd_min_deltaE_deut": round(float(out["min_deltaE_deuteranopia"].min()), 1),
        "cvd_min_deltaE_prot": round(float(out["min_deltaE_protanopia"].min()), 1),
        "cvd_min_deltaE_normal": round(float(out["min_deltaE_normal"].min()), 1),
        "cvd_min_lum_gap": round(float(out["min_luminance_gap"].min()), 3),
        "cvd_n_figures": int(len(out)),
        "cvd_all_okabe": bool((out["non_okabe_ito"] == "none").all()),
        "cvd_worst_figure": str(out.loc[out["min_deltaE_deuteranopia"].idxmin(), "figure"]),
    }
    return out, mac



def _arm(name: str) -> pd.DataFrame | None:
    """Load a revision arm, but only once it is COMPLETE.

    The campaign appends to its CSV as it goes and build_grid varies the acquisition and
    seed axes last, so a partial file is not a smaller balanced design -- it is a design
    missing whole levels. Analysing it silently produces a contrast between arms that are
    not the arms named. The grid JSON states the intended cell count; anything short of it
    is skipped rather than analysed.
    
    Notes:
        - Restrict to the CURRENT grid. The CSV is append-only and resume-safe, so it
          also
        - holds runs from any superseded grid -- retargeting this arm from full-length
        - georgiev to cheaper representations left 32 of them behind. They are a third
    """
    p = ARMS / f"mldex_{name}.csv"
    grid = S.ROOT / "mldex" / "hpc" / f"campaign_{name}.json"
    if not p.exists():
        print(f"  [skip] {p.name} not present yet")
        return None
    d = pd.read_csv(p)
    r = d.drop_duplicates("run_id")
    if grid.exists():
        import json as _json
        g = _json.loads(grid.read_text())
        cols = {"datasets": "dataset", "embeddings": "embedding", "models": "model",
                "n_start": "n_start", "n_gain": "n_gain", "acquisitions": "acquisition",
                "seeds": "seed", "delta_excl": "delta_excl", "start": "start",
                "hpo_every": "hpo_every"}
        before = len(r)
        for k, col in cols.items():
            if k in g and col in r.columns:
                r = r[r[col].isin(g[k])]
        if len(r) < before:
            print(f"  [{name}] dropped {before - len(r)} run(s) outside the current grid")
        want = 1
        for k in cols:
            want *= len(g.get(k, [None]))
        if len(r) < want:
            print(f"  [skip] {p.name} is {len(r)}/{want} runs -- still running")
            return None
    bad = r["final_status"].astype(str).str.startswith("error")
    if bad.any():
        print(f"  [{name}] {int(bad.sum())} errored runs dropped of {len(r)}")
    return r[~bad].copy()


def _paired(d: pd.DataFrame, keys: list[str], col: str, hi, lo, outcome="success"):
    sub = d[d[col].isin([hi, lo])]
    g = (sub.groupby(keys + [col], observed=True)[outcome].mean().unstack(col)).dropna()
    if hi not in g.columns or lo not in g.columns:
        return np.array([], float)
    return (100 * (g[hi] - g[lo])).to_numpy(float)


def _boot_ci(x, n_boot=N_BOOT):
    if len(x) < 2:
        return float(np.mean(x)) if len(x) else np.nan, np.nan, np.nan
    m = x[RNG.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def _signflip(x, n_mc=200000):
    if len(x) < 2:
        return np.nan
    obs = abs(x.mean())
    if len(x) <= 20:
        sg = np.array(list(product([-1.0, 1.0], repeat=len(x))))
        return float((np.abs(sg @ x / len(x)) >= obs - 1e-12).mean())
    w = RNG.choice([-1.0, 1.0], size=(n_mc, len(x)))
    return float(((np.abs((w * x[None, :]).mean(1)) >= obs - 1e-12).sum() + 1) / (n_mc + 1))



def eps_greedy_arm() -> tuple[pd.DataFrame | None, dict]:
    """eps_greedy_arm.
    
    Notes:
        - The four-library arm carries 12 clusters per library, which resolves about 12
          pp --
        - not enough to decide a PHOT contrast of the size the main corpus reports. The
        - PHOT-only extension restores the full n_start x n_gain grid there (48
          clusters) and
        - is merged in when present, so the PHOT rows below are read at the better
          resolution
        - The extension is PHOT-only and four times as many clusters, so it may NOT be
        - concatenated into the pooled row: 48 PHOT clusters against 12 for each of the
          other
        - three libraries weights the pooled estimate towards the one library whose
          contrast
        - has the opposite sign, and the pooled figure flips from -8.7 to +3.8 for that
          reason
        - alone. Pooled therefore stays on the balanced four-library arm; PHOT alone is
          read
        - from the extension, where it has the resolution the contrast needs.
        - The mechanism test. If the PHOT advantage is about calibrated uncertainty, an
        - exploration policy that consumes no uncertainty estimate should NOT reproduce
          it. If
        - it does reproduce it, the advantage is about perturbing a wrong ranking, and
          the
        - mechanism proposed in the mechanism subsection is wrong.
        - measurement rather than resolution binds.
    """
    print("\n[D.1] epsilon-greedy control for the acquisition result")
    r = _arm("rev_acq")
    if r is None:
        return None, {}
    ext = _arm("rev_eps")
    r_pooled = r
    r_perlib = r if ext is None else pd.concat([r[r.dataset != "PHOT"], ext],
                                               ignore_index=True)
    if ext is not None:
        print(f"  PHOT read from the {len(ext)}-run extension; pooled stays balanced")
    keys = ["n_start", "n_gain", "seed"]
    rows = []
    for ds in [None] + S.DATASET_ORDER:
        sub = r_pooled if ds is None else r_perlib[r_perlib.dataset == ds]
        k = (["dataset"] + keys) if ds is None else keys
        for hi, lo, lab in (("ei", "greedy", "EI - greedy"),
                            ("eps_greedy", "greedy", "eps-greedy - greedy"),
                            ("ei", "eps_greedy", "EI - eps-greedy")):
            d = _paired(sub, k, "acquisition", hi, lo)
            m, clo, chi = _boot_ci(d)
            rows.append({"stratum": "pooled" if ds is None else ds, "contrast": lab,
                         "n_clusters": len(d), "diff_pp": m, "ci_lo": clo, "ci_hi": chi,
                         "signflip_p": _signflip(d),
                         "excludes_zero": bool(clo > 0 or chi < 0)})
            print(f"  {('pooled' if ds is None else ds):7s} {lab:22s} "
                  f"{m:+7.2f} pp [{clo:+.2f},{chi:+.2f}] G={len(d)}")
    out = pd.DataFrame(rows)
    marg = (100 * r_perlib.groupby(["dataset", "acquisition"])["success"].mean()).round(2)
    print("\n  marginal success by library and policy:\n",
          marg.unstack().to_string())

    def get(stratum, contrast, field):
        s = out[(out.stratum == stratum) & (out.contrast == contrast)]
        return float(s[field].iloc[0]) if len(s) else np.nan

    ei_phot = get("PHOT", "EI - greedy", "diff_pp")
    eps_phot = get("PHOT", "eps-greedy - greedy", "diff_pp")
    reproduces = bool(get("PHOT", "eps-greedy - greedy", "ci_lo") > 0)
    share = float(eps_phot / ei_phot) if ei_phot and np.isfinite(ei_phot) else np.nan
    mac = {
        "eps_n_runs": int(len(r_pooled)) + (0 if ext is None else int(len(ext))),
        "eps_n_libs": int(r_pooled.dataset.nunique()),
        "eps_n_repr": int(r_pooled.embedding.nunique()),
        "eps_n_regr": int(r_pooled.model.nunique()),
        "eps_epsilon": 0.10,
        "eps_phot_ei": round(ei_phot, 1),
        "eps_phot_eps": round(eps_phot, 1),
        "eps_phot_eps_lo": round(get("PHOT", "eps-greedy - greedy", "ci_lo"), 1),
        "eps_phot_eps_hi": round(get("PHOT", "eps-greedy - greedy", "ci_hi"), 1),
        "eps_phot_ei_vs_eps": round(get("PHOT", "EI - eps-greedy", "diff_pp"), 1),
        "eps_phot_ei_vs_eps_lo": round(get("PHOT", "EI - eps-greedy", "ci_lo"), 1),
        "eps_phot_ei_vs_eps_hi": round(get("PHOT", "EI - eps-greedy", "ci_hi"), 1),
        "eps_pooled_eps": round(get("pooled", "eps-greedy - greedy", "diff_pp"), 1),
        "eps_pooled_eps_lo": round(get("pooled", "eps-greedy - greedy", "ci_lo"), 1),
        "eps_pooled_eps_hi": round(get("pooled", "eps-greedy - greedy", "ci_hi"), 1),
        "eps_pooled_ei": round(get("pooled", "EI - greedy", "diff_pp"), 1),
        "eps_reproduces_reversal": reproduces,
        "eps_share_of_ei": round(share, 2) if np.isfinite(share) else None,
        "eps_n_libs_eps_positive": int(
            ((out.contrast == "eps-greedy - greedy") & (out.stratum != "pooled")
             & (out.ci_lo > 0)).sum()),
        "eps_n_libs_eps_negative": int(
            ((out.contrast == "eps-greedy - greedy") & (out.stratum != "pooled")
             & (out.ci_hi < 0)).sum()),
        "eps_gfp_eps": round(get("GFP", "eps-greedy - greedy", "diff_pp"), 1),
        "eps_gfp_eps_lo": round(get("GFP", "eps-greedy - greedy", "ci_lo"), 1),
        "eps_gfp_eps_hi": round(get("GFP", "eps-greedy - greedy", "ci_hi"), 1),
        "eps_gfp_ei": round(get("GFP", "EI - greedy", "diff_pp"), 1),
        "eps_phot_ei_lo": round(get("PHOT", "EI - greedy", "ci_lo"), 1),
        "eps_phot_ei_hi": round(get("PHOT", "EI - greedy", "ci_hi"), 1),
        "eps_phot_ei_p": round(
            float(out[(out.stratum == "PHOT")
                      & (out.contrast == "EI - greedy")]["signflip_p"].iloc[0]), 4),
        "eps_phot_clusters": int(
            out[(out.stratum == "PHOT")
                & (out.contrast == "EI - greedy")]["n_clusters"].iloc[0]),
    }
    return out, mac



def phot_unfiltered_arm() -> tuple[pd.DataFrame | None, dict]:
    """phot_unfiltered_arm.
    
    Notes:
        - target density of the unfiltered library, for the sentence that says PHOT is
          the
        - sparsest landscape here with or without the filter
    """
    print("\n[D.2] PHOT with and without the stability prefilter")
    r = _arm("rev_phot")
    if r is None:
        return None, {}
    rows = []
    for de, g in r.groupby("delta_excl"):
        lab = "filtered (0.5)" if de < 900 else "unfiltered"
        rows.append({"arm": lab, "delta_excl": de, "n_runs": len(g),
                     "n_library": int(g.n_library.max()),
                     "library_max": float(g.library_max.max()),
                     "success_pct": 100 * g.success.mean(),
                     "success_greedy": 100 * g.loc[g.acquisition == "greedy",
                                                   "success"].mean(),
                     "success_ei": 100 * g.loc[g.acquisition == "ei", "success"].mean()})
    out = pd.DataFrame(rows).sort_values("delta_excl")
    print(out.round(2).to_string(index=False))

    keys = ["n_start", "n_gain", "seed", "embedding", "model", "acquisition"]
    d = _paired(r, keys, "delta_excl", 999.0, 0.5)
    m, lo, hi = _boot_ci(d)
    print(f"  unfiltered - filtered: {m:+.2f} pp [{lo:+.2f},{hi:+.2f}] over {len(d)} cells")
    acq = {}
    for de, g in r.groupby("delta_excl"):
        dd = _paired(g, ["n_start", "n_gain", "seed"], "acquisition", "ei", "greedy")
        acq[de] = _boot_ci(dd)
    f, u = acq[0.5], acq[999.0]
    print(f"  EI - greedy   filtered {f[0]:+.2f} [{f[1]:+.2f},{f[2]:+.2f}]   "
          f"unfiltered {u[0]:+.2f} [{u[1]:+.2f},{u[2]:+.2f}]")
    mac = {
        "phu_n_runs": int(len(r)),
        "phu_lib_filtered": int(out.iloc[0]["n_library"]),
        "phu_lib_unfiltered": int(out.iloc[-1]["n_library"]),
        "phu_succ_filtered": round(float(out.iloc[0]["success_pct"]), 1),
        "phu_succ_unfiltered": round(float(out.iloc[-1]["success_pct"]), 1),
        "phu_diff": round(m, 1), "phu_diff_lo": round(lo, 1), "phu_diff_hi": round(hi, 1),
        "phu_diff_excl0": bool(lo > 0 or hi < 0),
        "phu_ei_filtered": round(f[0], 1),
        "phu_ei_filtered_lo": round(f[1], 1), "phu_ei_filtered_hi": round(f[2], 1),
        "phu_ei_unfiltered": round(u[0], 1),
        "phu_ei_unfiltered_lo": round(u[1], 1), "phu_ei_unfiltered_hi": round(u[2], 1),
        "phu_reversal_survives": bool(u[1] > 0),
        "phu_density_unfiltered": round(
            1e5 * 2 / float(out.iloc[-1]["n_library"]), 2),
    }
    return out, mac



def yap1_sort_arm() -> tuple[pd.DataFrame | None, dict]:
    """yap1_sort_arm.
    
    Notes:
        - The overall figure can hide two offsetting moves, and here it does: the sort
          kind
        - changes which tied variants seed the campaign, and the two policies do not
          respond to
        - that the same way. Reported per policy for that reason.
        - Does YAP1 remain the easier of the YAP1/PHOT pair -- the comparison the
          mechanism
        - subsection rests on -- once its seed pool is rebuilt under a stable sort?
    """
    print("\n[C.2] YAP1 under the released sort and under a stable sort")
    r = _arm("rev_yap1")
    if r is None:
        return None, {}
    rows = []
    for st, g in r.groupby("start"):
        lab = "released (unstable sort)" if st == "ddg" else "stable sort"
        rows.append({"arm": lab, "start": st, "n_runs": len(g),
                     "success_pct": 100 * g.success.mean(),
                     "success_greedy": 100 * g.loc[g.acquisition == "greedy",
                                                   "success"].mean(),
                     "success_ei": 100 * g.loc[g.acquisition == "ei", "success"].mean()})
    out = pd.DataFrame(rows)
    print(out.round(2).to_string(index=False))
    keys = ["n_start", "n_gain", "seed", "embedding", "model", "acquisition"]
    d = _paired(r, keys, "start", "ddg_stable", "ddg")
    m, lo, hi = _boot_ci(d)
    print(f"  stable - released: {m:+.2f} pp [{lo:+.2f},{hi:+.2f}] over {len(d)} cells")
    per = {}
    for acq, g in r.groupby("acquisition"):
        dd = _paired(g, ["n_start", "n_gain", "seed", "embedding", "model"],
                     "start", "ddg_stable", "ddg")
        per[acq] = _boot_ci(dd) + (_signflip(dd), len(dd))
        print(f"    {acq:7s} {per[acq][0]:+.2f} pp [{per[acq][1]:+.2f},{per[acq][2]:+.2f}]"
              f"  p={per[acq][3]:.4f}  n={per[acq][4]}")
    mac = {
        "y1s_n_runs": int(len(r)),
        "y1s_succ_released": round(float(out.loc[out.start == "ddg",
                                                 "success_pct"].iloc[0]), 1),
        "y1s_succ_stable": round(float(out.loc[out.start == "ddg_stable",
                                               "success_pct"].iloc[0]), 1),
        "y1s_diff": round(m, 1), "y1s_diff_lo": round(lo, 1), "y1s_diff_hi": round(hi, 1),
        "y1s_diff_excl0": bool(lo > 0 or hi < 0),
    }
    for acq, v in per.items():
        tag = {"greedy": "Greedy", "ei": "Ei"}.get(acq, acq.title())
        mac[f"y1s_{tag.lower()}"] = round(v[0], 1)
        mac[f"y1s_{tag.lower()}_lo"] = round(v[1], 1)
        mac[f"y1s_{tag.lower()}_hi"] = round(v[2], 1)
        mac[f"y1s_{tag.lower()}_excl0"] = bool(v[1] > 0 or v[2] < 0)
    mac["y1s_still_easy"] = bool(out["success_pct"].min() > 50.0)
    return out, mac



def main() -> int:
    runs = pd.read_parquet(DERIVED / "runs.parquet")
    runs = runs[runs["n_start"] <= S.PRIMARY_NSTART_MAX].copy()
    macros: dict = {}

    df, m = difficulty_orderings(runs); macros.update(m)
    df.to_csv(T / "library_difficulty_orderings.csv", index=False)

    ca, m = colour_audit(); macros.update(m)
    ca.to_csv(T / "colour_accessibility.csv", index=False)

    for fn, name in ((eps_greedy_arm, "eps_greedy_control"),
                     (phot_unfiltered_arm, "phot_unfiltered_arm"),
                     (yap1_sort_arm, "yap1_sort_arm")):
        tbl, m = fn()
        if tbl is not None:
            tbl.to_csv(T / f"{name}.csv", index=False)
            macros.update(m)

    macros = {k: v for k, v in macros.items() if v is not None}
    S.write_numbers(macros, "block")
    print(f"\nwrote {len(macros)} numbers")
    return 0


if __name__ == "__main__":
    sys.exit(main())
