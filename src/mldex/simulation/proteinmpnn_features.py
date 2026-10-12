# MLDEx - ProteinMPNN structure features for mldex
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""ProteinMPNN structure features for mldex.

ProteinMPNN's ``unconditional_probs`` gives, in ONE forward pass over a backbone,
per-position amino-acid log-probabilities conditioned only on the structure
(shape (L, 21), alphabet ``ACDEFGHIKLMNPQRSTVWYX``). Each variant's feature is then
the model log-prob of that variant's own residue at each position -> an (n, L)
matrix answering "how structurally plausible is each residue?". Because the
log-prob matrix depends only on the (shared) WT backbone, it is computed once per
dataset and cached, so scoring 167k variants costs one model call, not 167k.

Needs the WT backbone PDB (data/structures/pdb/<dataset>.pdb, from AlphaFold3)
and a local clone of ProteinMPNN (MIT). Set MLDEX_PROTEINMPNN_DIR to override
the default tools/ProteinMPNN. Dataset is taken from MLDEX_DATASET (set by
data.encode_cached).
"""
import os

import numpy as np

ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
_AA = {a: i for i, a in enumerate(ALPHABET)}
_LOGP_CACHE = {}


def _repo_dir():
    return os.environ.get("MLDEX_PROTEINMPNN_DIR") or os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "tools", "ProteinMPNN")


def backbone_logp(pdb_path, model_weight="v_48_020.pt", device=None):
    """Per-position backbone-conditioned AA log-probs (L, 21) for one PDB."""
    import sys
    import torch
    repo = _repo_dir()
    if not os.path.isdir(repo):
        raise RuntimeError(
            f"ProteinMPNN repo not found at {repo}. Clone it: "
            "git clone https://github.com/dauparas/ProteinMPNN tools/ProteinMPNN "
            "(or set MLDEX_PROTEINMPNN_DIR). See src/mldex/EXTRAS.md.")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from protein_mpnn_utils import (parse_PDB, tied_featurize, StructureDatasetPDB,
                                    ProteinMPNN)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    pdb_dict_list = parse_PDB(pdb_path)
    dataset = StructureDatasetPDB(pdb_dict_list, truncate=None, max_length=200000)
    protein = dataset[0]
    all_chains = [item[-1:] for item in list(pdb_dict_list[0]) if item[:9] == "seq_chain"]
    chain_id_dict = {pdb_dict_list[0]["name"]: (all_chains, [])}
    feat = tied_featurize([protein], device, chain_id_dict)
    X, S, mask = feat[0], feat[1], feat[2]
    chain_encoding_all = feat[5]
    residue_idx = feat[12]
    ckpt_path = os.path.join(repo, "vanilla_model_weights", model_weight)
    ckpt = torch.load(ckpt_path, map_location=device)
    model = ProteinMPNN(num_letters=21, node_features=128, edge_features=128,
                        hidden_dim=128, num_encoder_layers=3, num_decoder_layers=3,
                        k_neighbors=ckpt["num_edges"])
    model.to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    with torch.no_grad():
        log_p = model.unconditional_probs(X, mask, residue_idx, chain_encoding_all)
    wt_from_pdb = "".join(ALPHABET[i] for i in S[0].cpu().numpy())
    return log_p[0].cpu().numpy().astype(np.float32), wt_from_pdb


def encode(sequences):
    from .structures import pdb_path
    ds = os.environ.get("MLDEX_DATASET")
    if not ds or not os.path.exists(pdb_path(ds)):
        raise RuntimeError(
            "proteinmpnn_probs needs MLDEX_DATASET set and a WT backbone PDB at "
            f"data/structures/pdb/<dataset>.pdb (dataset={ds}). "
            "Provision structures via data/structures/organize.py.")
    if ds not in _LOGP_CACHE:
        _LOGP_CACHE[ds] = backbone_logp(pdb_path(ds))[0]
    logp = _LOGP_CACHE[ds]
    L = logp.shape[0]
    rows = np.arange(L)
    out = np.zeros((len(sequences), L), dtype=np.float32)
    for k, s in enumerate(sequences):
        m = min(len(s), L)
        idx = np.fromiter((_AA.get(a, 20) for a in s[:m]), dtype=np.int64, count=m)
        out[k, :m] = logp[rows[:m], idx]
    return out
