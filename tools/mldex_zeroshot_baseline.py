# MLDEx - Zero-shot-ranked screening as a label-free comparator for guided campaigns
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Zero-shot-ranked screening as a label-free comparator for guided campaigns.

A practitioner who will not train a model can still rank the library with an unsupervised
structure-conditioned model and screen the top of that ranking. That is a stronger and more
honest comparator than uniform screening, and it needs no labels at all.

Both encoders already cached for the campaign are per-position log-probability matrices of
shape (n_variants, sequence_length), so a zero-shot score is available without any new model
inference: for a variant, the mean log-probability over the positions it mutates. Defined in
advance; no variant of the score is selected on the outcome.

Reports, per landscape: the Spearman correlation of the zero-shot score with measured fitness,
and the success of screening the top A of that ranking, for A in BUDGETS, against uniform
screening of the same A.

Usage (on the cluster, where cache/ lives):
    PYTHONPATH=src python tools/mldex_zeroshot_baseline.py --out results/derived/zeroshot.csv

Author: Raj
License: MIT
"""
import argparse
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.environ.get("MLDEX_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE = os.environ.get("MLDEX_CACHE_DIR", os.path.join(ROOT, "cache"))
BUDGETS = (100, 200, 400, 1000)
ENCODERS = ("proteinmpnn_probs", "esm_if1")
_MUT = re.compile(r"^([A-Za-z])(\d+)([A-Za-z*])$")


def positions(mutant):
    out = []
    for tok in str(mutant).split(":"):
        m = _MUT.match(tok.strip())
        if m:
            out.append(int(m.group(2)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from mldex.simulation.data import load_dataset

    rows = []
    libs = sorted(x[:-4] for x in os.listdir(os.path.join(ROOT, "data", "libraries"))
                  if x.endswith(".csv"))
    for lib in libs:
        df = load_dataset(lib)
        raw = pd.read_csv(os.path.join(ROOT, "data", "libraries", f"{lib}.csv"))
        if len(raw) != len(df):            # load_dataset drops ragged rows; realign on mutant
            raw = raw.set_index("mutant").reindex(df["mutant"]).reset_index()
        y = df["Norm_Score_1"].to_numpy()
        thr = np.sort(y)[::-1][int(np.ceil(len(y) / 1000)) - 1]
        is_target = y >= thr
        pos = [positions(m) for m in df["mutant"]]
        for enc in ENCODERS:
            f = os.path.join(CACHE, f"{lib}__{enc}.X.npy")
            if not os.path.exists(f):
                continue
            X = np.load(f, mmap_mode="r")
            L = X.shape[1]
            score = np.full(len(df), np.nan)
            for i, ps in enumerate(pos):
                ok = [p - 1 for p in ps if 1 <= p <= L]
                if ok:
                    score[i] = float(np.asarray(X[i, ok]).mean())
            good = np.isfinite(score)
            if good.sum() < 100:
                continue
            rho = spearmanr(score[good], y[good]).correlation
            # screen the top A of the zero-shot ranking; both directions are reported because
            # the sign of a log-probability score against fitness is not fixed a priori
            order_hi = np.argsort(-np.where(good, score, -np.inf))
            order_lo = np.argsort(np.where(good, score, np.inf))
            rec = dict(dataset=lib, encoder=enc, n=len(df), n_targets=int(is_target.sum()),
                       spearman=rho, density=is_target.mean())
            for A in BUDGETS:
                rec[f"zs_hi_{A}"] = float(is_target[order_hi[:A]].any())
                rec[f"zs_lo_{A}"] = float(is_target[order_lo[:A]].any())
                rec[f"screen_{A}"] = float(1 - (1 - is_target.mean()) ** A)
            rows.append(rec)
            print(f"  {lib:9s} {enc:18s} rho={rho:+.3f}", flush=True)
    T = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    T.to_csv(a.out, index=False)
    print(T.groupby("encoder")[["spearman"] + [f"zs_hi_{A}" for A in BUDGETS]
                               + [f"screen_{A}" for A in BUDGETS]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
