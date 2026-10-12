# MLDEx - Mutation-site and WT-delta pooling — variant features focused on the mutations
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Mutation-site and WT-delta pooling — variant features focused on the mutations.

Mean-pooling a PLM over the whole protein dilutes the signal that actually
changed; in a fixed-length substitution DMS the fitness signal is local to the
mutated positions. These meta-embeddings build a fixed-length (n, d) feature from
a base representation's *per-residue* reps (RESIDUE_PROVIDERS), using only the
positions where each variant differs from the wild type:

- ``site:<base>``  = mean of the base's per-residue reps at the mutated positions.
- ``delta:<base>`` = mean of (variant - WT) per-residue reps at the mutated
  positions (the local change relative to wild type).

WT is the per-column consensus of the library (the reference AA is the plurality
at every position in a substitution DMS). Reps are streamed one sequence at a
time, so nothing of size (n, L, d) is ever materialised — safe for PHOT (167k).

A variant with no substitution (the WT row) gets a zero vector. Only defined for
fixed-length libraries; ragged input raises a clear error.

Notes:
    - Curated site/delta variants. Descriptors run now (CPU); PLM ones run once their
    - base is provisioned (GPU) — same registry, so all are selectable grid axes.
"""
import os
from collections import Counter

import numpy as np

from .embeddings import RESIDUE_PROVIDERS, register_embedding


def wt_consensus(sequences, sample=5000):
    """Reference sequence = per-column plurality AA (from a sample; WT dominates)."""
    seqs = sequences if len(sequences) <= sample else sequences[:sample]
    L = len(sequences[0])
    cols = [Counter() for _ in range(L)]
    for s in seqs:
        if len(s) != L:
            raise ValueError("site/delta pooling needs a fixed-length (substitution) "
                             f"library; found lengths {L} and {len(s)}.")
    for s in seqs:
        for i, a in enumerate(s):
            cols[i][a] += 1
    return "".join(c.most_common(1)[0][0] for c in cols)


def reference_wt(sequences):
    """Authoritative WT for the library.

    Prefers the dataset's stored WT sequence (via MLDEX_DATASET, set by
    data.encode_cached) because per-column consensus mislabels heavily-mutated
    positions — e.g. PHOT pos 27 and YAP1 pos 9/38 are mutated so often that the
    mutant residue is the plurality. Falls back to the consensus when no stored WT
    is available or its length does not match the library.
    """
    L = len(sequences[0])
    ds = os.environ.get("MLDEX_DATASET")
    if ds:
        try:
            from .msa import wt_sequence
            wt = wt_sequence(ds)
            if len(wt) == L:
                return wt
        except Exception:
            pass
    return wt_consensus(sequences)


def _mut_positions(s, wt):
    return [i for i, (a, b) in enumerate(zip(s, wt)) if a != b]


def make_site(base, delta=False):
    """Build a site/delta pooling encoder over a registered residue provider."""
    def encode(sequences):
        """encode.
        
        Notes:
            - WT reps first (single extra forward pass), then each variant in order.
        """
        sequences = list(sequences)
        if not sequences:
            return np.zeros((0, 0), dtype=np.float32)
        provider = RESIDUE_PROVIDERS[base]
        wt = reference_wt(sequences)
        L = len(wt)
        it = provider([wt] + sequences)
        wt_res = np.asarray(next(it), dtype=np.float32)
        d = wt_res.shape[1]
        out = np.zeros((len(sequences), d), dtype=np.float32)
        for k, (s, res) in enumerate(zip(sequences, it)):
            if len(s) != L:
                raise ValueError("site/delta pooling needs a fixed-length library.")
            muts = _mut_positions(s, wt)
            if not muts:
                continue
            M = np.asarray(res, dtype=np.float32)[muts]
            if delta:
                M = M - wt_res[muts]
            out[k] = M.mean(0)
        return out
    return encode


SITE_BASES = ["one_hot", "georgiev", "blosum62", "physchem", "kidera",
              "esm2_t33_650M", "prot_t5", "prost_t5", "esmc_600m", "ankh_base",
              "slae"]


def register_site_variants():
    for b in SITE_BASES:
        if b in RESIDUE_PROVIDERS:
            register_embedding(f"site:{b}")(make_site(b, delta=False))
            register_embedding(f"delta:{b}")(make_site(b, delta=True))
