# MLDEx - ProSST structure-aware variant features for mldex
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""ProSST structure-aware variant features for mldex.

ProSST (AI4Protein/ProSST-2048) is a masked-LM conditioned on discrete local-
structure tokens (a GVP autoencoder + k-means quantizer over the WT backbone). One
forward pass over the WT sequence + WT structure tokens gives per-position AA
log-probabilities; each variant's feature is logP(its residue | WT context, WT
structure) at each position -> (n, L). Structure tokens and the WT log-prob matrix
are computed once per dataset and cached.

Needs the ProSST repo (structure quantizer assets ship inside it; clone to
tools/ProSST or set MLDEX_PROSST_DIR) + transformers + torch_geometric/
torch_scatter + biotite. fair-esm/ProSST target an old biotite API, so we shim the
renamed function to work with modern (numpy-2) biotite. Dataset from
MLDEX_DATASET (set by data.encode_cached).
"""
import os
import sys

import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
_LOGP_CACHE = {}
_SST_CACHE = {}
_LM = {}


def _repo_dir():
    return os.environ.get("MLDEX_PROSST_DIR") or os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "tools", "ProSST")


def _shim_biotite():
    import biotite.structure as bs
    if not hasattr(bs, "filter_backbone") and hasattr(bs, "filter_peptide_backbone"):
        bs.filter_backbone = bs.filter_peptide_backbone


def _structure_tokens(pdb_path):
    repo = _repo_dir()
    if not os.path.isdir(repo):
        raise RuntimeError(
            f"ProSST repo not found at {repo}. Clone it: "
            "git clone https://github.com/ai4protein/ProSST tools/ProSST "
            "(or set MLDEX_PROSST_DIR). See src/mldex/EXTRAS.md.")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    _shim_biotite()
    from prosst.structure.get_sst_seq import SSTPredictor
    res = SSTPredictor(structure_vocab_size=2048).predict_from_pdb(pdb_path)
    r0 = res[0] if isinstance(res, list) else res
    sst = (r0.get("2048_sst_seq") or r0.get("sst_seq")) if isinstance(r0, dict) else res
    return list(sst)


def _load_lm(device):
    if "m" not in _LM:
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained("AI4Protein/ProSST-2048", trust_remote_code=True)
        model = AutoModelForMaskedLM.from_pretrained("AI4Protein/ProSST-2048",
                                                     trust_remote_code=True).eval().to(device)
        _LM["m"] = (tok, model)
    return _LM["m"]


def backbone_logp(pdb_path, wt_sequence, device=None):
    """Per-position ProSST log-probs (L, 20) over the 20 AAs for one protein."""
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    sst = _structure_tokens(pdb_path)
    if len(sst) != len(wt_sequence):
        raise RuntimeError(f"ProSST structure tokens ({len(sst)}) != WT length "
                           f"({len(wt_sequence)}); check the PDB/WT alignment.")
    tok, model = _load_lm(device)
    enc = tok([wt_sequence], return_tensors="pt")
    ss = torch.tensor([1, *[i + 3 for i in sst], 2], dtype=torch.long).unsqueeze(0)
    with torch.no_grad():
        out = model(input_ids=enc["input_ids"].to(device),
                    attention_mask=enc["attention_mask"].to(device),
                    ss_input_ids=ss.to(device))
    logits = torch.log_softmax(out.logits[:, 1:-1], dim=-1).squeeze(0)
    vocab = tok.get_vocab()
    idx = [vocab[a] for a in AA]
    return logits[:, idx].cpu().numpy().astype(np.float32)


def encode(sequences):
    from .structures import pdb_path
    from .msa import wt_sequence
    ds = os.environ.get("MLDEX_DATASET")
    if not ds or not os.path.exists(pdb_path(ds)):
        raise RuntimeError("prosst needs MLDEX_DATASET + WT PDB at "
                           f"data/structures/pdb/<dataset>.pdb (dataset={ds}).")
    if ds not in _LOGP_CACHE:
        _LOGP_CACHE[ds] = backbone_logp(pdb_path(ds), wt_sequence(ds))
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
