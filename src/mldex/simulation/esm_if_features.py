# MLDEx - ESM-IF1 (inverse folding) structure features for mldex
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""ESM-IF1 (inverse folding) structure features for mldex.

ESM-IF1 (GVP-transformer) gives, for a fixed WT backbone, per-position conditional
amino-acid log-probabilities (teacher-forced on the WT sequence). Each variant's
feature is the model log-prob of its own residue at each position -> (n, L): how
compatible each residue is with the fold. Computed once per dataset (one (L, 20)
matrix) and cached, so scoring all variants costs one forward pass.

Needs the WT backbone PDB (data/structures/pdb/<dataset>.pdb) and fair-esm's
inverse-folding stack (torch-scatter/-geometric + biotite). fair-esm targets an old
biotite API; we shim the renamed function so a modern (numpy-2) biotite works.
Dataset comes from MLDEX_DATASET (set by data.encode_cached).
"""
import os

import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
_LOGP_CACHE = {}
_MODEL = {}


def _shim_biotite():
    import biotite.structure as bs
    if not hasattr(bs, "filter_backbone") and hasattr(bs, "filter_peptide_backbone"):
        bs.filter_backbone = bs.filter_peptide_backbone


def _load_model(device):
    if "m" not in _MODEL:
        import esm
        model, alphabet = esm.pretrained.esm_if1_gvp4_t16_142M_UR50()
        _MODEL["m"] = (model.eval().to(device), alphabet)
    return _MODEL["m"]


def backbone_logp(pdb_path, chain="A", device=None):
    """Per-position backbone-conditioned AA log-probs (L, 20) + WT sequence."""
    _shim_biotite()
    import torch
    import esm.inverse_folding.util as U
    from esm.inverse_folding.util import CoordBatchConverter
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, alphabet = _load_model(device)
    coords, wt = U.load_coords(pdb_path, chain)
    bc = CoordBatchConverter(alphabet)
    c, conf, _strs, tokens, pad = bc([(coords, None, wt)], device=device)
    prev = tokens[:, :-1]
    with torch.no_grad():
        logits, _ = model.forward(c, pad, conf, prev)
    lp = torch.log_softmax(logits, dim=1)[0]
    idx = [alphabet.get_idx(a) for a in AA]
    return lp[idx].T.cpu().numpy().astype(np.float32), wt


def encode(sequences):
    from .structures import pdb_path
    ds = os.environ.get("MLDEX_DATASET")
    if not ds or not os.path.exists(pdb_path(ds)):
        raise RuntimeError(
            "esm_if1 needs MLDEX_DATASET set and a WT backbone PDB at "
            f"data/structures/pdb/<dataset>.pdb (dataset={ds}).")
    if ds not in _LOGP_CACHE:
        _LOGP_CACHE[ds] = backbone_logp(pdb_path(ds))[0]
    logp = _LOGP_CACHE[ds]
    L = logp.shape[0]
    rows = np.arange(L)
    aa_idx = {a: i for i, a in enumerate(AA)}
    out = np.zeros((len(sequences), L), dtype=np.float32)
    for k, s in enumerate(sequences):
        m = min(len(s), L)
        idx = np.fromiter((aa_idx.get(a, 0) for a in s[:m]), dtype=np.int64, count=m)
        out[k, :m] = logp[rows[:m], idx]
    return out
