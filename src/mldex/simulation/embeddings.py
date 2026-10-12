# MLDEx - Embedding registry — pluggable protein representations
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Embedding registry — pluggable protein representations.

Each embedding is a callable ``encode(sequences: list[str]) -> np.ndarray (n, d)``.
On-the-fly encoders reuse the tested encoders in Code/src; new ones (integer,
physicochemical) are native; PLM encoders (ESM-2 family, ESM-1v) use fair-esm
and are mean-pooled. Library-level disk caching is handled in data.py, so each
encoder is invoked at most once per (dataset, embedding).

Add a new representation with @register_embedding("name").

Notes:
    - Per-residue providers: name -> fn(sequences) -> iterator of (L_i, d) float arrays,
    - one per input sequence, in order. Used by mutation-site / WT-delta pooling
    - ever materialising an (n, L, d) tensor. A base that supports site/delta pooling
    - registers a residue provider here; its pooled EMBEDDINGS entry is the residue
    - net charge at pH 7; residue volume in cubic angstroms, Zamyatnin 1972).
"""
import os
import sys

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "Code"))

EMBEDDINGS = {}

RESIDUE_PROVIDERS = {}


def register_embedding(name):
    def deco(fn):
        EMBEDDINGS[name] = fn
        return fn
    return deco


def register_residues(name):
    def deco(fn):
        RESIDUE_PROVIDERS[name] = fn
        return fn
    return deco


def _otf(method):
    def encode(sequences):
        from .otf import generate_sequence_encodings
        arrs = generate_sequence_encodings(method, list(sequences))
        return np.asarray([np.ravel(np.asarray(a, dtype=np.float32)) for a in arrs])
    return encode


def _otf_residues(method):
    """Per-residue (L, d) arrays for a Code/src on-the-fly encoder (pre-flatten)."""
    def residues(sequences):
        from .otf import generate_sequence_encodings
        for a in generate_sequence_encodings(method, list(sequences)):
            yield np.asarray(a, dtype=np.float32)
    return residues


for _m in ("one_hot", "georgiev", "blosum45", "blosum50", "blosum62", "blosum80", "blosum90"):
    register_embedding(_m)(_otf(_m))
    register_residues(_m)(_otf_residues(_m))


AA = "ACDEFGHIKLMNPQRSTVWY"
_AA_IDX = {a: i for i, a in enumerate(AA)}


@register_embedding("integer")
def _integer(sequences):
    """Ordinal AA index per residue (1..20), flattened. Cheapest baseline."""
    return np.asarray([[_AA_IDX.get(a, 0) + 1 for a in s] for s in sequences],
                      dtype=np.float32)


@register_residues("integer")
def _integer_residues(sequences):
    for s in sequences:
        yield np.asarray([[_AA_IDX.get(a, 0) + 1] for a in s], dtype=np.float32)


_KD = dict(zip(AA, [1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8, 1.9,
                    -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3]))
_CHG = {a: 0.0 for a in AA}
_CHG.update({"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.1})
_VOL = dict(zip(AA, [88.6, 108.5, 111.1, 138.4, 189.9, 60.1, 153.2, 166.7, 168.6,
                     166.7, 162.9, 114.1, 112.7, 143.8, 173.4, 89.0, 116.1, 140.0,
                     227.8, 193.6]))


def _physchem_res(a):
    return [_KD.get(a, 0.0), _CHG.get(a, 0.0), _VOL.get(a, 0.0) / 100.0]


@register_embedding("physchem")
def _physchem(sequences):
    """3 interpretable per-residue scalars (hydropathy, charge, volume), flattened."""
    out = []
    for s in sequences:
        row = []
        for a in s:
            row += _physchem_res(a)
        out.append(row)
    return np.asarray(out, dtype=np.float32)


@register_residues("physchem")
def _physchem_residues(sequences):
    for s in sequences:
        yield np.asarray([_physchem_res(a) for a in s], dtype=np.float32)


_ESM_LOADERS = {
    "esm2_t33_650M": "esm2_t33_650M_UR50D",
    "esm1v": "esm1v_t33_650M_UR90S_1",
}


def _plm_residues(loader_name):
    """Per-residue (L, d) reps from a fair-esm model (BOS/EOS stripped)."""
    def residues(sequences):
        import torch
        import esm
        model, alphabet = getattr(esm.pretrained, loader_name)()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.eval().to(device)
        bc = alphabet.get_batch_converter()
        rep_layer = model.num_layers
        bs = 8
        try:
            with torch.no_grad():
                for i in range(0, len(sequences), bs):
                    batch = [(str(j), s) for j, s in enumerate(sequences[i:i + bs])]
                    _, _, toks = bc(batch)
                    toks = toks.to(device)
                    out = model(toks, repr_layers=[rep_layer])["representations"][rep_layer]
                    for k, (_, s) in enumerate(batch):
                        yield out[k, 1:len(s) + 1].float().cpu().numpy()
        finally:
            model.cpu()
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
    return residues


def _plm(loader_name):
    res = _plm_residues(loader_name)
    def encode(sequences):
        return np.asarray([r.mean(0) for r in res(sequences)], dtype=np.float32)
    return encode


for _name, _loader in _ESM_LOADERS.items():
    register_embedding(_name)(_plm(_loader))
    register_residues(_name)(_plm_residues(_loader))


def _t5_residues(model_id, prefix=""):
    """Per-residue (L, d) reps from a ProtTrans T5 encoder (residue tokens only)."""
    def residues(sequences):
        import re
        import torch
        from transformers import T5Tokenizer, T5EncoderModel
        tok = T5Tokenizer.from_pretrained(model_id, do_lower_case=False)
        model = T5EncoderModel.from_pretrained(model_id)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device).eval()
        if device == "cpu":
            model = model.float()
        bs = 8
        try:
            with torch.no_grad():
                for i in range(0, len(sequences), bs):
                    clean = [re.sub(r"[UZOB]", "X", s.upper()) for s in sequences[i:i + bs]]
                    spaced = [((prefix + " ") if prefix else "") + " ".join(list(s)) for s in clean]
                    enc = tok(spaced, add_special_tokens=True, padding="longest", return_tensors="pt")
                    ids = enc.input_ids.to(device)
                    att = enc.attention_mask.to(device)
                    out = model(input_ids=ids, attention_mask=att).last_hidden_state
                    for k, s in enumerate(clean):
                        yield out[k, :len(s)].float().cpu().numpy()
        finally:
            model.cpu()
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
    return residues


def _t5(model_id, prefix=""):
    res = _t5_residues(model_id, prefix)
    def encode(sequences):
        return np.asarray([r.mean(0) for r in res(sequences)], dtype=np.float32)
    return encode


register_embedding("prot_t5")(_t5("Rostlab/prot_t5_xl_half_uniref50-enc"))
register_embedding("prost_t5")(_t5("Rostlab/ProstT5", prefix="<AA2fold>"))
register_residues("prot_t5")(_t5_residues("Rostlab/prot_t5_xl_half_uniref50-enc"))
register_residues("prost_t5")(_t5_residues("Rostlab/ProstT5", prefix="<AA2fold>"))


@register_embedding("concat:georgiev+esm2_t33_650M")
def _concat_example(sequences):
    """Example meta-embedding: concatenate a cheap otf encoder with a PLM."""
    return np.concatenate([EMBEDDINGS["georgiev"](sequences),
                           EMBEDDINGS["esm2_t33_650M"](sequences)], axis=1)


def make_concat(*names):
    """Factory for an on-demand concatenation of registered embeddings."""
    def encode(sequences):
        return np.concatenate([EMBEDDINGS[n](sequences) for n in names], axis=1)
    return encode


from . import extras  # noqa: E402,F401  (imported last; registers into EMBEDDINGS)

from . import pooling  # noqa: E402
pooling.register_site_variants()
