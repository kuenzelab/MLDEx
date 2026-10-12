# MLDEx - VenusREM variant features for mldex (ProSST + MSA retrieval fusion)
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""VenusREM variant features for mldex (ProSST + MSA retrieval fusion).

VenusREM = the ProSST structure-conditioned per-position log-probs blended toward
the per-column amino-acid frequencies of the protein's MSA, with weight alpha
(0.8 default; alpha=0 recovers ProSST). One fused (L, 20) log-prob matrix per
dataset; each variant's feature is the fused logP of its residue at each position
-> (n, L).

Reuses mldex.simulation.prosst_features for the ProSST half (needs the ProSST repo + WT
PDB) and the AF3 MSA (data/structures/msa/<dataset>.a3m). Dataset comes from
MLDEX_DATASET. This is a faithful approximation of the repo's aa_seq_aln logit
mode over the query window (our AF3 query spans the full WT, so the whole length is
fused).
"""
import os

import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
_FUSED_CACHE = {}
_ALPHA = float(os.environ.get("MLDEX_VENUSREM_ALPHA", "0.8"))


def _msa_column_logp(msa_path, L, max_seqs=None):
    """Per-column AA log-frequencies (L, 20) from an a3m MSA (match columns)."""
    from .msa import read_a3m
    depth = int(os.environ.get("MLDEX_MSA_DEPTH", "0")) or None
    _headers, seqs = read_a3m(msa_path, max_seqs=(max_seqs or depth or 100000))
    aa_idx = {a: i for i, a in enumerate(AA)}
    counts = np.zeros((L, 20), dtype=np.float64)
    for s in seqs:
        if len(s) != L:
            continue
        for i, a in enumerate(s):
            j = aa_idx.get(a)
            if j is not None:
                counts[i, j] += 1.0
    freq = counts / np.clip(counts.sum(1, keepdims=True), 1.0, None)
    return np.log(freq + 1e-6).astype(np.float32)


def _fused_logp(ds):
    from .structures import pdb_path, msa_path
    from .msa import wt_sequence
    from .prosst_features import backbone_logp
    wt = wt_sequence(ds)
    prosst_lp = backbone_logp(pdb_path(ds), wt)
    L = prosst_lp.shape[0]
    mp = msa_path(ds)
    if not os.path.exists(mp):
        raise RuntimeError(f"VenusREM needs an MSA at {mp} (data/structures/msa/).")
    msa_lp = _msa_column_logp(mp, L)
    return (1.0 - _ALPHA) * prosst_lp + _ALPHA * msa_lp


def encode(sequences):
    from .structures import pdb_path
    ds = os.environ.get("MLDEX_DATASET")
    if not ds or not os.path.exists(pdb_path(ds)):
        raise RuntimeError("venus_rem needs MLDEX_DATASET + WT PDB + MSA "
                           f"(dataset={ds}).")
    if ds not in _FUSED_CACHE:
        _FUSED_CACHE[ds] = _fused_logp(ds)
    logp = _FUSED_CACHE[ds]
    L = logp.shape[0]
    rows = np.arange(L)
    aa_idx = {a: i for i, a in enumerate(AA)}
    out = np.zeros((len(sequences), L), dtype=np.float32)
    for k, s in enumerate(sequences):
        m = min(len(s), L)
        idx = np.fromiter((aa_idx.get(a, 0) for a in s[:m]), dtype=np.int64, count=m)
        out[k, :m] = logp[rows[:m], idx]
    return out
