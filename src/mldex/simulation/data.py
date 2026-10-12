# MLDEx - Dataset loading, normalization, and the library-level encoding CACHE
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Dataset loading, normalization, and the library-level encoding CACHE.

The cache is the main speedup: each (dataset, embedding) library is encoded once
to a dense matrix on disk (src/mldex/cache/<dataset>__<embedding>.npz) and reused
by every run that shares it — no per-cycle, per-run re-encoding.

Notes:
    - big PLM caches can overflow the (full) project disk; allow redirect to NVME.
"""
import os

import numpy as np
import pandas as pd

from .embeddings import EMBEDDINGS, make_concat

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
DATA_DIR = os.environ.get("MLDEX_DATA_DIR", os.path.join(REPO_ROOT, "data", "libraries"))
# Cache OUTSIDE the package. It holds one dense matrix per (library, representation) --
# hundreds of GB for this grid -- and the default put it inside src/, where it would be
# picked up by an editable install, an rsync of the source tree, and any packaging step.
CACHE_DIR = (os.environ.get("MLDEX_CACHE_DIR")
             or os.environ.get("MLDEX_CACHE_DIR")
             or os.path.join(REPO_ROOT, "cache"))


SCORE_COLS = ("Norm_Score_1", "DMS_score", "DMS_Score")


def _normalised_score(df: pd.DataFrame) -> pd.Series:
    """Fitness on [0, 1], from whichever score column the table carries.

    ProteinGym's released tables have `DMS_score` and nothing else. `Norm_Score_1` was added
    by the predecessor project, so requiring it -- as this function used to -- fails on every
    library staged straight from the release, which is all sixteen of them.

    When it is absent the score is min-max normalised WITHIN the library, which is what the
    published study documents fitness to be. Two consequences worth stating: the maximum
    becomes exactly 1.0, so a fraction-of-maximum endpoint is a fixed cut at 0.95; and the
    transform is monotone, so the percentile endpoint (the primary one) and every rank
    statistic are unaffected by it.
    """
    for c in SCORE_COLS:
        if c in df.columns:
            s = pd.to_numeric(df[c], errors="coerce")
            if c == "Norm_Score_1":
                return s
            lo, hi = s.min(), s.max()
            return (s - lo) / (hi - lo) if hi > lo else s * 0.0
    raise KeyError(f"no score column; expected one of {SCORE_COLS}, got {list(df.columns)}")


def load_dataset(name):
    """Load a ProteinGym substitution library; keep rectangular (single length)."""
    df = pd.read_csv(os.path.join(DATA_DIR, f"{name}.csv"))
    seq_col = "mutated_sequence" if "mutated_sequence" in df.columns else df.columns[1]
    df = df.assign(Norm_Score_1=_normalised_score(df))
    keep = ["mutant", seq_col, "Norm_Score_1"]
    if "ΔΔG" in df.columns:
        keep.append("ΔΔG")
    df = df[keep].rename(columns={seq_col: "seq", "ΔΔG": "ddg"})
    df = df.dropna(subset=["seq", "Norm_Score_1"])
    df["seq"] = df["seq"].astype(str)
    modal = df["seq"].str.len().mode().iloc[0]
    df = df[df["seq"].str.len() == modal].reset_index(drop=True)
    if "ddg" not in df.columns:
        df["ddg"] = 0.0
    df["ddg"] = pd.to_numeric(df["ddg"], errors="coerce").fillna(0.0)
    return df


def _encoder(embedding):
    if embedding in EMBEDDINGS:
        return EMBEDDINGS[embedding]
    if embedding.startswith("concat:"):
        return make_concat(*embedding[len("concat:"):].split("+"))
    raise KeyError(f"unknown embedding '{embedding}'")


def encode_cached(name, embedding, force=False, verbose=True):
    """Return (ids, X, y, ddg) for the whole library, using/creating a disk cache.

    X is stored UNCOMPRESSED (.npy) and loaded with mmap_mode='r' so that all
    parallel workers share ONE OS-page-cached copy instead of each holding a
    private in-RAM matrix (the runner's per-worker matrix cache would otherwise
    accumulate every embedding a worker touches -> OOM on PHOT-scale libraries).
    Small metadata (ids/y/ddg) stays in a compressed .npz.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    safe = embedding.replace(":", "_").replace("+", "-")
    stem = os.path.join(CACHE_DIR, f"{name}__{safe}")
    xpath, mpath = stem + ".X.npy", stem + ".meta.npz"
    legacy = stem + ".npz"
    if os.path.exists(xpath) and os.path.exists(mpath) and not force:
        X = np.load(xpath, mmap_mode="r")
        z = np.load(mpath, allow_pickle=True)
        return list(z["ids"]), X, z["y"], z["ddg"]
    if os.path.exists(legacy) and not force:
        z = np.load(legacy, allow_pickle=True)
        np.save(xpath, np.asarray(z["X"], dtype=np.float32))
        np.savez_compressed(mpath, ids=z["ids"], y=z["y"], ddg=z["ddg"])
        return list(z["ids"]), np.load(xpath, mmap_mode="r"), z["y"], z["ddg"]
    df = load_dataset(name)
    if verbose:
        print(f"[encode] {name}/{embedding}: {len(df)} variants (|seq|={len(df['seq'].iloc[0])}) ...",
              flush=True)
    os.environ["MLDEX_DATASET"] = name
    X = np.asarray(_encoder(embedding)(list(df["seq"])), dtype=np.float32)
    ids = df["mutant"].tolist()
    y = df["Norm_Score_1"].to_numpy(np.float32)
    ddg = df["ddg"].to_numpy(np.float32)
    np.save(xpath, X)
    np.savez_compressed(mpath, ids=np.array(ids, dtype=object), y=y, ddg=ddg)
    if verbose:
        print(f"[encode] cached -> {xpath}  (X={X.shape})", flush=True)
    return ids, np.load(xpath, mmap_mode="r"), y, ddg
