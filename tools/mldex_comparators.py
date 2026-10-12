# MLDEx - Comparators for the guidance premium, and bounds on what selection could achieve
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Comparators for the guidance premium, and bounds on what selection could achieve.

Four groups. Each one answers "compared with what?", which is the question a success rate on
its own cannot:

R1  The guidance premium charged honestly. Total assays (initial set + acquired), and
    unconditional success, so campaigns whose initial draw already held a target are
    counted rather than excluded, against the analytic random-screening curve. Counting
    acquired assays only, against the measured random arm, flatters the method twice: it
    does not charge for the initial set, and the comparator is handicapped by the same
    plateau rule the guided arms enjoy.

R2  Zero-shot-ranked screening as a label-free comparator, from
    tools/mldex_zeroshot_baseline.py.

R3  Whether the selection-rule comparison survives resampling the landscapes: landscape
    bootstrap, permutation null, and the pooled score of each rule's pick.

R4  Whether within-campaign selection could do better. The selector is given the cycle-1
    ranking quality of every combination on its own campaign, which uses labels it could
    not see, so it is an upper bound on any real cross-validated selector.

Writes R1-R4 as CSVs and every quantity to R_quantities.json.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mldex_final_tables import load  # noqa: E402

RNG = np.random.default_rng(20261009)
NBOOT = 300

EMBLABEL = {"one_hot": "one-hot", "blosum45": "BLOSUM45", "blosum50": "BLOSUM50",
            "blosum62": "BLOSUM62", "blosum80": "BLOSUM80", "blosum90": "BLOSUM90",
            "georgiev": "Georgiev", "kidera": "Kidera", "physchem": "physchem",
            "esm2_t33_650M": "ESM-2 650M", "prot_t5": "ProtT5", "prost_t5": "ProstT5",
            "ankh_base": "Ankh-base", "saprot_650m": "SaProt 650M", "prosst": "ProSST",
            "venus_rem": "VenusREM", "esmc_600m": "ESM-C 600M", "esm_if1": "ESM-IF1",
            "proteinmpnn_probs": "ProteinMPNN", "slae": "SLAE",
            "site:georgiev": "site:Georgiev", "site:prot_t5": "site:ProtT5",
            "site:esm2_t33_650M": "site:ESM-2", "site:slae": "site:SLAE",
            "delta:georgiev": "delta:Georgiev", "delta:prot_t5": "delta:ProtT5",
            "delta:esm2_t33_650M": "delta:ESM-2", "delta:slae": "delta:SLAE"}
MODLABEL = {"elastic_net": "elastic net", "lightgbm": "LightGBM", "linear": "linear",
            "mlp": "MLP", "rf": "RF", "ridge": "ridge", "svr": "SVR", "xgboost": "XGBoost"}

class Quantities:
    """The quantities this tool reports, each at the precision it is reported to.

    Stored as text rather than as a bare float, because the precision is part of the
    result: a contrast resolved to one decimal should not come back out of a file looking
    as though it were resolved to fifteen. A duplicate name raises, since two different
    quantities under one name is how a result silently becomes the wrong result.
    """

    def __init__(self):
        self.v = {}

    def __setitem__(self, k, val):
        assert k not in self.v, f"duplicate quantity {k}"
        self.v[k] = val

    def pp(self, k, x, d=1):
        self[k] = f"{100 * float(x):.{d}f}"

    def num(self, k, x, d=2):
        self[k] = f"{float(x):.{d}f}"

    def i(self, k, x, comma=True):
        self[k] = f"{int(round(float(x))):,}" if comma else str(int(round(float(x))))

    def combo(self, k, emb, mod):
        self[k] = f"{EMBLABEL.get(emb, emb)} + {MODLABEL.get(mod, mod)}"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--final", default="results/derived/final")
    ap.add_argument("--out", default="results/derived/final")
    a = ap.parse_args()
    N, info = Quantities(), {}

    runs, _ = load(a.runs)
    ng = runs[runs["model"] != "gaussian_process"].copy()
    el = ng[~ng["prim_at_start"]]
    thr = pd.read_csv(a.runs.replace(".parquet", "_thresholds.csv"), index_col=0)
    dens = thr["n_prim_targets"] / thr["n_loaded"]
    N.i("screenHalfAnalytic", np.log(.5) / np.log(1 - dens.mean()), comma=False)

    rows = []
    for ns in (100, 200, 500, 1000):
        for A in (100, 400):
            per = []
            for lib, d in ng[ng["n_start"] == ns].groupby("dataset"):
                c = d["prim_at_start"].mean()
                cond = d[(~d["prim_at_start"]) & (d["acquisition"] == "greedy")][f"prim_at_{A}"].mean()
                if np.isnan(cond):
                    continue
                per.append((c + (1 - c) * cond, 1 - (1 - dens[lib]) ** (ns + A)))
            if not per:
                continue
            g, s = np.mean([x[0] for x in per]), np.mean([x[1] for x in per])
            rows.append(dict(n_start=ns, acquired=A, total=ns + A, guided=g, screen=s,
                             fold=g / s, n_libs=len(per)))
    T = pd.DataFrame(rows)
    T.to_csv(f"{a.final}/R1_total_assay_comparison.csv", index=False)
    for _, r in T.iterrows():
        tag = f"N{int(r.n_start)}A{int(r.acquired)}"
        N.num(f"foldTotal{tag}", r["fold"], 2)
        N.pp(f"guidedTotal{tag}", r["guided"])
        N.pp(f"screenTotal{tag}", r["screen"])
        N[f"libsTotal{tag}"] = str(int(r["n_libs"]))
    N.num("foldTotalMax", T["fold"].max(), 1)
    N.num("foldTotalMin", T["fold"].min(), 1)
    eq = []
    d100 = ng[ng["n_start"] == 100]
    for A in (100, 200, 400):
        per, pm = [], []
        for lib, x in d100.groupby("dataset"):
            c = x["prim_at_start"].mean()
            cond = x[(~x["prim_at_start"]) & (x["acquisition"] == "greedy")][f"prim_at_{A}"].mean()
            if np.isnan(cond):
                continue
            per.append(c + (1 - c) * cond)
            pm.append(dens[lib])
        u, p = np.mean(per), np.mean(pm)
        eq.append((100 + A, np.log(1 - u) / np.log(1 - p) / (100 + A)))
    N.num("assaySavingHonestMin", min(e[1] for e in eq), 1)
    N.num("assaySavingHonestMax", max(e[1] for e in eq), 1)

    zpath = f"{a.final}/zeroshot.csv"
    if os.path.exists(zpath):
        z = pd.read_csv(zpath)
        zi = z[z["encoder"] == "esm_if1"].set_index("dataset")
        N.num("zsRho", zi["spearman"].mean(), 2)
        N.num("zsRhoMpnn", z[z["encoder"] == "proteinmpnn_probs"]["spearman"].mean(), 2)
        for ns, A in ((100, 100), (100, 400), (200, 400)):
            Tb = ns + A
            rr = []
            for lib, d in ng[ng["n_start"] == ns].groupby("dataset"):
                if lib not in zi.index:
                    continue
                c = d["prim_at_start"].mean()
                cond = d[(~d["prim_at_start"]) & (d["acquisition"] == "greedy")][f"prim_at_{A}"].mean()
                if np.isnan(cond):
                    continue
                bs = [100, 200, 400, 1000]
                lo = max(b for b in bs if b <= Tb)
                hi = min(b for b in bs if b >= Tb)
                zs = zi.loc[lib, f"zs_hi_{lo}"] if lo == hi else (
                    zi.loc[lib, f"zs_hi_{lo}"] + (zi.loc[lib, f"zs_hi_{hi}"] - zi.loc[lib, f"zs_hi_{lo}"])
                    * (Tb - lo) / (hi - lo))
                rr.append((c + (1 - c) * cond, zs))
            pd.DataFrame(rr, columns=["guided", "zeroshot"],
                         index=[l for l, _ in ng[ng["n_start"] == ns].groupby("dataset")
                                if l in zi.index and not np.isnan(
                                    ng[(ng["n_start"] == ns) & (ng["dataset"] == l)
                                       & (~ng["prim_at_start"]) & (ng["acquisition"] == "greedy")]
                                    [f"prim_at_{A}"].mean())]
                         ).to_csv(f"{a.final}/R2_zeroshot_T{Tb}.csv")
            G = np.mean([x[0] for x in rr])
            Z = np.mean([x[1] for x in rr])
            tag = f"T{Tb}"
            N.pp(f"zsGuided{tag}", G)
            N.pp(f"zsScreen{tag}", Z)
            N[f"zsGuidedWins{tag}"] = str(int(sum(1 for x in rr if x[0] > x[1])))
            N[f"zsLibs{tag}"] = str(len(rr))
            N.pp(f"zsDiff{tag}", G - Z)

    g = el[(el["acquisition"] == "greedy") & (el["embedding"] != "esmc_600m")].copy()
    g["combo"] = g["embedding"] + "+" + g["model"]
    for ep, tag in (("prim_at_400", "Four"), ("prim_at_100", "One")):
        per = g.groupby(["combo", "dataset"])[ep].mean().unstack()
        n = len(per)
        rk = per.rank(ascending=False)
        pooled = per.mean(axis=1)

        def lolo(P, R, rule, q=0.10):
            out = []
            for h in P.columns:
                tr, rt = P.drop(columns=h), R.drop(columns=h)
                pick = tr.mean(axis=1).idxmax() if rule == "leader" else (rt <= n * q).sum(axis=1).idxmax()
                out.append(P[h][pick])
            return float(np.mean(out))

        lead, freq = lolo(per, rk, "leader"), lolo(per, rk, "freq")
        N.pp(f"selDiff{tag}", freq - lead)
        bs = []
        for _ in range(NBOOT):
            cols = RNG.choice(per.columns, len(per.columns), replace=True)
            P = per[cols].copy()
            P.columns = [f"{c}__{i}" for i, c in enumerate(cols)]
            R = P.rank(ascending=False)
            bs.append(lolo(P, R, "freq") - lolo(P, R, "leader"))
        N.pp(f"selDiff{tag}Lo", np.percentile(bs, 2.5))
        N.pp(f"selDiff{tag}Hi", np.percentile(bs, 97.5))
        pl = {}
        for rule in ("leader", "freq"):
            picks = [(per.drop(columns=h).mean(axis=1).idxmax() if rule == "leader"
                      else (rk.drop(columns=h) <= n * 0.10).sum(axis=1).idxmax())
                     for h in per.columns]
            pl[rule] = float(np.mean([pooled[p] for p in picks]))
        N.pp(f"selPooledLeader{tag}", pl["leader"])
        N.pp(f"selPooledFreq{tag}", pl["freq"])
        N.pp(f"selCurse{tag}", pl["leader"] - lead)
        N.pp(f"selPooledBest{tag}", pooled.max())
        e, m = pooled.idxmax().split("+")
        N.combo(f"selPooledBestName{tag}", e, m)
        nl = {"leader": [], "freq": []}
        for _ in range(100):
            P = per.apply(lambda col: pd.Series(RNG.permutation(col.values), index=per.index))
            R = P.rank(ascending=False)
            for rule in ("leader", "freq"):
                nl[rule].append(lolo(P, R, rule))
        N.pp(f"selNullLeader{tag}", np.mean(nl["leader"]))
        N.pp(f"selNullFreq{tag}", np.mean(nl["freq"]))
        N.pp(f"selGridMedian{tag}", per.median().mean())

    for ep, tag in (("prim_at_400", "Four"), ("prim_at_100", "One")):
        d = g.dropna(subset=[ep, "spearman_c1"])
        rr = []
        for _, x in d.groupby(["dataset", "n_start", "n_gain", "seed"]):
            if len(x) < 50:
                continue
            fx = x.loc[x["combo"] == "saprot_650m+ridge", ep]
            rr.append(dict(dataset=x["dataset"].iloc[0], within=x.loc[x["spearman_c1"].idxmax(), ep],
                           fixed=fx.mean() if len(fx) else np.nan))
        W = pd.DataFrame(rr).groupby("dataset").mean(numeric_only=True).dropna()
        W.to_csv(f"{a.final}/R4_within_campaign_{ep}.csv")
        N.pp(f"withinCampaign{tag}", W["within"].mean())
        N.pp(f"withinFixed{tag}", W["fixed"].mean())
        N[f"withinWins{tag}"] = str(int((W["within"] > W["fixed"]).sum()))
        N[f"withinLibs{tag}"] = str(len(W))
    d = g.dropna(subset=["prim_at_400", "spearman_c1"])
    rho = [spearmanr(x["spearman_c1"], x["prim_at_400"]).correlation
           for _, x in d.groupby(["dataset", "n_start", "n_gain", "seed"])
           if len(x) > 50 and x["prim_at_400"].nunique() > 1]
    N.num("cycleOneRho", np.nanmedian(rho), 2)
    N["cycleOneScenarios"] = str(len(rho))

    comp = el.groupby("n_start")["dataset"].nunique()
    for ns in (100, 200, 500, 1000):
        N[f"libsAtN{ns}"] = str(int(comp.get(ns, 0)))

    json.dump(N.v, open(os.path.join(a.out, "R_quantities.json"), "w"), indent=2,
              sort_keys=True)
    print(f"wrote {len(N.v)} quantities to {a.out}/R_quantities.json")
    for k in ("foldTotalN100A100", "foldTotalN1000A100", "assaySavingHonestMin",
              "assaySavingHonestMax", "zsScreenT200", "zsGuidedT200", "selDiffFourLo",
              "selDiffFourHi", "selCurseFour", "withinCampaignOne", "withinFixedOne"):
        print(f"  {k} = {N.v.get(k)}")

if __name__ == "__main__":
    main()
