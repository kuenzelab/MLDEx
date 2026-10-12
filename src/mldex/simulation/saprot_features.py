# MLDEx - SaProt structure-aware embeddings for mldex
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""SaProt structure-aware embeddings for mldex.

SaProt tokens combine each residue's amino acid with its Foldseek 3Di structural
letter (token = ``<AA><3di lower>``). The 3Di string comes from the WT backbone
and is treated as fixed across substitutions, so for a variant we pair its residue
AAs with the WT 3Di and mean-pool SaProt's per-residue hidden states -> (n, d).

Needs: the ``foldseek`` binary (to derive 3Di from the PDB), ``transformers`` +
the HF SaProt weights, and the WT PDB (structures/pdb/<dataset>.pdb). Dataset comes
from MLDEX_DATASET (set by data.encode_cached). Any missing piece raises a
clear error; the campaign records it as a skip and continues.
"""
import os
import shutil
import subprocess
import tempfile

import numpy as np

_HF = {"saprot_650m": "westlake-repl/SaProt_650M_AF2",
       "saprot_35m": "westlake-repl/SaProt_35M_AF2"}
_3DI_CACHE = {}
_MODEL_CACHE = {}


def foldseek_3di(pdb_path, chain=None):
    """Return the Foldseek 3Di string for a PDB (one chain)."""
    fs = shutil.which("foldseek")
    if not fs:
        raise RuntimeError("SaProt needs the `foldseek` binary "
                           "(conda install -c conda-forge -c bioconda foldseek).")
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "out.tsv")
        subprocess.run([fs, "structureto3didescriptor", "-v", "0", "--threads", "1",
                        "--chain-name-mode", "1", pdb_path, out],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        best = None
        with open(out) as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                name, aa_seq, struc_seq = parts[0], parts[1], parts[2]
                if chain and not name.endswith(f"_{chain}"):
                    continue
                if best is None or len(struc_seq) > len(best[1]):
                    best = (aa_seq, struc_seq)
    if best is None:
        raise RuntimeError(f"foldseek produced no 3Di for {pdb_path}")
    return best[0], best[1]


def _combined_tokens(aa_seq, struc_3di):
    """SaProt input string: per residue, amino acid + lowercased 3Di letter."""
    n = min(len(aa_seq), len(struc_3di))
    return "".join(aa_seq[i] + struc_3di[i].lower() for i in range(n))


def _load(hf_id):
    if hf_id not in _MODEL_CACHE:
        import torch
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(hf_id)
        model = AutoModel.from_pretrained(hf_id)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device).eval()
        _MODEL_CACHE[hf_id] = (tok, model, device)
    return _MODEL_CACHE[hf_id]


def make_encoder(name):
    hf_id = _HF[name]

    def encode(sequences):
        import torch
        from .structures import pdb_path
        ds = os.environ.get("MLDEX_DATASET")
        if not ds or not os.path.exists(pdb_path(ds)):
            raise RuntimeError(
                f"{name} needs MLDEX_DATASET + WT PDB at structures/pdb/<ds>.pdb "
                f"(dataset={ds}).")
        if ds not in _3DI_CACHE:
            _, struc = foldseek_3di(pdb_path(ds))
            _3DI_CACHE[ds] = struc
        struc = _3DI_CACHE[ds]
        tok, model, device = _load(hf_id)
        feats, bs = [], 8
        with torch.no_grad():
            for i in range(0, len(sequences), bs):
                combined = [_combined_tokens(s, struc) for s in sequences[i:i + bs]]
                enc = tok(combined, return_tensors="pt", padding=True)
                enc = {k: v.to(device) for k, v in enc.items()}
                out = model(**enc).last_hidden_state
                for k, s in enumerate(sequences[i:i + bs]):
                    L = min(len(s), len(struc))
                    feats.append(out[k, 1:1 + L].mean(0).float().cpu().numpy())
        return np.asarray(feats, dtype=np.float32)
    return encode
