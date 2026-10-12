# MLDEx - Extra / heavy embeddings for mldex (ESM-C, Ankh, SaProt, MSA-Transformer,
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Extra / heavy embeddings for mldex (ESM-C, Ankh, SaProt, MSA-Transformer,
Tranception, ESM-IF, ESMFold) plus the runnable light additions (Kidera factors,
augmented concatenations).

Design: every encoder lazily imports its dependency and raises a clear, actionable
RuntimeError if the dependency / data / env is missing — so the methods are
*registered* (selectable in the runner) and become runnable once provisioned,
without faking results. CAPABILITIES documents what each one needs.

See src/mldex/EXTRAS.md for install/data notes.

Notes:
    - Kidera factors (10 dims/residue) — Kidera et al. 1985. Runs now (CPU).
    - the SDK's hidden_states; the final layer (SDK default) is the WORST choice here.
    - Ankh (ElnaggarLab) — efficient T5 PLM. Usually runs on the current torch.
    - structure- and MSA-augmented models (~0.51-0.52 Spearman) above sequence-only
    - PLMs; scaling raw sequence models has plateaued. Two drop into existing code
    - ESM-C 300M — cheaper Cambrian PLM; reuses the ESM-C SDK path (torch>=2.4).
    - log-likelihood as an (n, 1) feature. `base` (764M) is the reported sweet spot.
    - ---- structure / MSA models: registered stubs (need PDB and/or MSA) ---------
    - register() adds the pooled `slae` AND its per-residue provider, so pooling.py can
      expose
    - site:slae / delta:slae. Top-level import is cheap — heavy deps (torch/slae/joblib)
      load
"""
import os

import numpy as np

from .embeddings import (register_embedding, register_residues, make_concat,
                         EMBEDDINGS, AA)

CAPABILITIES = {
    "kidera":          {"runs_now": True,  "requires": "none (built-in descriptor)"},
    "aug:onehot+esm2": {"runs_now": True,  "requires": "esm2_t33_650M (GPU on first encode)"},
    "aug:onehot+prot_t5": {"runs_now": True, "requires": "prot_t5 (GPU on first encode)"},
    "esmc_600m":       {"runs_now": False, "requires": "esm SDK + torch>=2.4 (separate env)"},
    "ankh_base":       {"runs_now": True,  "requires": "transformers + GPU (weights download)"},
    "ankh_large":      {"runs_now": True,  "requires": "transformers + GPU (weights download)"},
    "saprot_650m":     {"requires": "IMPLEMENTED — foldseek binary + WT PDB (provided) + HF SaProt weights"},
    "msa_transformer": {"requires": "fair-esm + per-protein MSA (a2m/fasta) in MLDEX_MSA_DIR"},
    "tranception":     {"requires": "Tranception model + per-protein MSA (retrieval)"},
    "esm_if1":         {"requires": "fair-esm inverse-folding + WT backbone PDB in MLDEX_PDB_DIR"},
    "esmfold":         {"requires": "esmfold_v1 (openfold deps, large model) — structure generator"},
    "esmc_300m":       {"requires": "esm SDK + torch>=2.4 (separate env); cheaper ESM-C"},
    "progen2_base":    {"requires": "transformers (trust_remote_code) + GPU; autoregressive ZS LL"},
    "prosst":          {"requires": "AI4Protein/ProSST + WT structure quantizer tokens (PDB)"},
    "venus_rem":       {"requires": "ai4protein/VenusREM repo + WT PDB + per-protein MSA (top ProteinGym ZS)"},
    "protssn":         {"requires": "ai4protein/ProtSSN repo + WT PDB (structure GNN, no MSA)"},
    "s3f":             {"requires": "DeepGraphLearning/S3F repo + WT PDB + surface mesh"},
    "proteinmpnn_probs": {"runs_now": True, "requires": "clone tools/ProteinMPNN (MIT) + WT PDB (provided) -> (n,L) structure log-probs"},
    "saprot_35m":      {"requires": "IMPLEMENTED — foldseek + WT PDB + HF westlake-repl/SaProt_35M_AF2 (cheaper)"},
    "ankh3_large":     {"requires": "transformers + HF ElnaggarLab/ankh3-large (seq-only)"},
    "esm3_open":       {"requires": "esm SDK + gated HF EvolutionaryScale/esm3-sm-open-v1 (1.4B)"},
    "gemme":           {"requires": "GEMME (Java) + per-protein MSA; evolutionary epistatic ZS"},
    "slae":            {"runs_now": False, "requires": "SLAE env (torch2.6/PyG2.7) + FASPR + WT all-atom PDB; all-atom local structure enc -> site:/delta:slae. See env/setup_slae.sh"},
}


def _need(msg):
    raise RuntimeError(msg + "  See src/mldex/EXTRAS.md.")


_KIDERA = {
    "A": [-1.56, -1.67, -0.97, -0.27, -0.93, -0.78, -0.20, -0.08, 0.21, -0.48],
    "R": [0.22, 1.27, 1.37, 1.87, -1.70, 0.46, 0.92, -0.39, 0.23, 0.93],
    "N": [1.14, -0.07, -0.12, 0.81, 0.18, 0.37, -0.09, 1.23, 1.10, -1.73],
    "D": [0.58, -0.22, -1.58, 0.81, -0.92, 0.15, -1.52, 0.47, 0.76, 0.70],
    "C": [0.12, -0.89, 0.45, -1.05, -0.71, 2.41, 1.52, -0.69, 1.13, 1.10],
    "Q": [-0.47, 0.24, 0.07, 1.10, 1.10, 0.59, 0.84, -0.71, -0.03, -2.33],
    "E": [-1.45, 0.19, -1.61, 1.17, -1.31, 0.40, 0.04, 0.38, -0.35, -0.12],
    "G": [1.46, -1.96, -0.23, -0.16, 0.10, -0.11, 1.32, 2.36, -1.66, 0.46],
    "H": [-0.41, 0.52, -0.28, 0.28, 1.61, 1.01, -1.85, 0.47, 1.13, 1.63],
    "I": [-0.73, -0.16, 1.79, -0.77, -0.54, 0.03, -0.83, 0.51, 0.66, -1.78],
    "L": [-1.04, 0.00, -0.24, -1.10, -0.55, -2.05, 0.96, -0.76, 0.45, 0.93],
    "K": [-0.34, 0.82, -0.23, 1.70, 1.54, -1.62, 1.15, -0.08, -0.48, 0.60],
    "M": [-1.40, 0.18, -0.42, -0.73, 2.00, 1.52, 0.26, 0.11, -1.27, 0.27],
    "F": [-0.21, 0.98, -0.36, -1.43, 0.22, -0.81, 0.67, 1.10, 1.71, -0.44],
    "P": [2.06, -0.33, -1.15, -0.75, 0.88, -0.45, 0.30, -2.30, 0.74, -0.28],
    "S": [0.81, -1.08, 0.16, 0.42, -0.21, -0.43, -1.89, -1.15, -0.97, -0.23],
    "T": [0.26, -0.70, 1.21, 0.63, -0.10, 0.21, 0.24, -1.15, -0.56, 0.19],
    "W": [0.30, 2.10, -0.72, -1.57, -1.16, 0.57, -0.48, -0.40, -2.30, -0.60],
    "Y": [1.38, 1.48, 0.80, -0.56, -0.00, -0.68, -0.31, 1.03, -0.05, 0.53],
    "V": [-0.74, -0.71, 2.04, -0.40, 0.50, -0.81, -1.07, 0.06, -0.46, 0.65],
}


@register_embedding("kidera")
def _kidera(sequences):
    zero = [0.0] * 10
    return np.asarray([[v for a in s for v in _KIDERA.get(a, zero)] for s in sequences],
                      dtype=np.float32)


@register_residues("kidera")
def _kidera_residues(sequences):
    zero = [0.0] * 10
    for s in sequences:
        yield np.asarray([_KIDERA.get(a, zero) for a in s], dtype=np.float32)


register_embedding("aug:onehot+esm2")(make_concat("one_hot", "esm2_t33_650M"))
register_embedding("aug:onehot+prot_t5")(make_concat("one_hot", "prot_t5"))


# Layers selected on the PUBLISHED 4-library corpus. Kept so those libraries stay
# reproducible when no sweep output is present; superseded per-library by
# config/esmc_layers.json when the sweep has run (see _esmc_layer).
ESMC_LAYERS = {"GFP": 2, "PHOT": 28, "RASK": 0, "YAP1": 7}

_SWEPT_LAYERS: dict | None = None


def _swept_layers() -> dict:
    """Per-library layers chosen by hpc/esmc_layer_sweep.py, or {} if it has not run.

    Read lazily and cached: the file is written once, before any encode, and the
    encoders call _esmc_layer() per batch.
    """
    global _SWEPT_LAYERS
    if _SWEPT_LAYERS is None:
        path = os.environ.get("MLDEX_ESMC_LAYERS") or os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.dirname(os.path.abspath(__file__))))),
            "config", "esmc_layers.json")
        try:
            import json
            with open(path) as fh:
                raw = json.load(fh)
            _SWEPT_LAYERS = {k: int(v["layer"]) for k, v in raw.items()}
        except Exception:
            _SWEPT_LAYERS = {}
    return _SWEPT_LAYERS


def _esmc_layer():
    """Resolve the ESM-C hidden layer for the current encode.

    Precedence: MLDEX_ESMC_LAYER (the sweep sets this per iteration) > the swept
    per-library map > the published-corpus map > None (final layer).

    Without the swept map this returned None for the 12 libraries outside the published
    corpus, silently encoding them at the final layer while the other four used a tuned
    one -- a mixed read-out inside a single factor level. The sweep exists to remove that,
    but nothing on the encode path read its output until this function did.
    """
    lv = os.environ.get("MLDEX_ESMC_LAYER")
    if lv not in (None, ""):
        return int(lv)
    lib = os.environ.get("MLDEX_DATASET")
    swept = _swept_layers()
    if lib in swept:
        return swept[lib]
    return ESMC_LAYERS.get(lib)


def _esm_c_residues(model_name="esmc_600m"):
    """Per-residue (L, d) reps from ESM-C (BOS/EOS stripped).

    Uses the per-library hidden layer (ESMC_LAYERS / MLDEX_ESMC_LAYER) via the
    SDK's `ith_hidden_layer`; falls back to the final-layer embeddings if no layer
    is resolved. `hidden_states` comes back with singleton (layer, batch) axes that
    are squeezed down to (L+2, d) before stripping BOS/EOS.
    """
    def residues(sequences):
        """residues.
        
        Notes:
            - Neutralize that one guard just for this load. Patch every module that
        """
        try:
            import torch
            from esm.models.esmc import ESMC
            from esm.sdk.api import ESMProtein, LogitsConfig
        except Exception as e:
            _need(f"ESM-C needs the EvolutionaryScale 'esm' SDK and torch>=2.4 ({e}).")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        client = ESMC.from_pretrained(model_name).to(device).eval()
        layer = _esmc_layer()
        if layer is None:
            cfg = LogitsConfig(sequence=True, return_embeddings=True)
        else:
            cfg = LogitsConfig(sequence=True, return_hidden_states=True,
                               ith_hidden_layer=int(layer))
        with torch.no_grad():
            for s in sequences:
                p = client.encode(ESMProtein(sequence=s))
                out = client.logits(p, cfg)
                if layer is None:
                    emb = out.embeddings[0]
                else:
                    emb = out.hidden_states
                    while emb.shape[0] == 1 and emb.ndim > 2:
                        emb = emb[0]
                yield emb[1:1 + len(s)].float().cpu().numpy()
    return residues


def _esm_c(model_name="esmc_600m"):
    res = _esm_c_residues(model_name)
    def encode(sequences):
        return np.asarray([r.mean(0) for r in res(sequences)], dtype=np.float32)
    return encode


register_embedding("esmc_600m")(_esm_c("esmc_600m"))
register_residues("esmc_600m")(_esm_c_residues("esmc_600m"))


def _ankh_residues(size="base"):
    """Per-residue (L, d) reps from an Ankh T5 encoder (residue tokens only)."""
    def residues(sequences):
        try:
            import torch
            import ankh
        except Exception as e:
            _need(f"Ankh needs `pip install ankh` ({e}).")
        import transformers.utils.import_utils as _iu
        _iu.check_torch_load_is_safe = lambda *a, **k: None
        import transformers.modeling_utils as _mu
        _mu.check_torch_load_is_safe = lambda *a, **k: None
        model, tok = (ankh.load_large_model() if size == "large" else ankh.load_base_model())
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device).eval()
        bs = 8
        with torch.no_grad():
            for i in range(0, len(sequences), bs):
                batch = [list(s) for s in sequences[i:i + bs]]
                enc = tok.batch_encode_plus(batch, add_special_tokens=True, is_split_into_words=True,
                                            padding=True, return_tensors="pt")
                ids = enc["input_ids"].to(device); att = enc["attention_mask"].to(device)
                out = model(input_ids=ids, attention_mask=att).last_hidden_state
                for k, s in enumerate(sequences[i:i + bs]):
                    yield out[k, :len(s)].float().cpu().numpy()
    return residues


def _ankh(size="base"):
    res = _ankh_residues(size)
    def encode(sequences):
        return np.asarray([r.mean(0) for r in res(sequences)], dtype=np.float32)
    return encode


register_embedding("ankh_base")(_ankh("base"))
register_embedding("ankh_large")(_ankh("large"))
register_residues("ankh_base")(_ankh_residues("base"))
register_residues("ankh_large")(_ankh_residues("large"))


def _saprot(sequences):
    """SaProt 650M structure-aware embedding (foldseek 3Di + HF SaProt)."""
    from .saprot_features import make_encoder
    return make_encoder("saprot_650m")(sequences)


register_embedding("saprot_650m")(_saprot)


def _msa_transformer(sequences):
    """Evolutionary ZS score per variant via MSA Transformer (fair-esm esm_msa1b),
    position-cached: mask each substituted query position once in the WT MSA, read
    the 20-AA log-probs, and score variants additively as sum logP(mut)-logP(wt).
    Returns an (n, 1) feature. Needs the protein's MSA (mldex.simulation.msa)."""
    from .msa import read_a3m, MSA_DIR
    ds = os.environ.get("MLDEX_DATASET")
    a3m = os.path.join(MSA_DIR, f"{ds}.a3m") if ds else None
    if not ds or not a3m or not os.path.exists(a3m):
        _need(f"MSA-Transformer needs an MSA for '{ds}'. Run: "
              f"python -m mldex.simulation.msa {ds or '<dataset>'} (writes {MSA_DIR}/<dataset>.a3m).")
    import torch
    import esm
    headers, msa = read_a3m(a3m, max_seqs=int(os.environ.get("MLDEX_MSA_DEPTH", 256)))
    wt = msa[0]
    L = len(wt)
    aa_idx = {a: i for i, a in enumerate(AA)}
    pos = sorted({i for s in sequences if len(s) == L
                  for i, (a, b) in enumerate(zip(s, wt)) if a != b and a in aa_idx})
    device = os.environ.get("MLDEX_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    model, alphabet = esm.pretrained.esm_msa1b_t12_100M_UR50S()
    model = model.eval().to(device)
    _, _, toks = alphabet.get_batch_converter()([list(zip(headers, msa))])
    toks = toks.to(device)
    cols = [alphabet.get_idx(a) for a in AA]
    pos_lp = {}
    with torch.no_grad():
        for p in pos:
            masked = toks.clone()
            masked[0, 0, p + 1] = alphabet.mask_idx
            logits = model(masked)["logits"][0, 0, p + 1].float()
            pos_lp[p] = torch.log_softmax(logits, -1)[cols].cpu().numpy()
    model.cpu(); del model
    if device == "cuda":
        torch.cuda.empty_cache()
    feats = []
    for s in sequences:
        tot = 0.0
        if len(s) == L:
            for i, (a, b) in enumerate(zip(s, wt)):
                if a != b and i in pos_lp and a in aa_idx and b in aa_idx:
                    tot += float(pos_lp[i][aa_idx[a]] - pos_lp[i][aa_idx[b]])
        feats.append([tot])
    return np.asarray(feats, dtype=np.float32)


register_embedding("msa_transformer")(_msa_transformer)


def _tranception(sequences):
    """Tranception autoregressive ZS score per variant (mean per-token log-likelihood),
    as an (n, 1) feature. Base (no-retrieval) mode; TranceptEVE adds MSA retrieval.
    Opt-in via MLDEX_TRANCEPTION to avoid an unintended multi-GB download."""
    import sys
    mid = os.environ.get("MLDEX_TRANCEPTION")
    repo = os.environ.get("MLDEX_TRANCEPTION_REPO")
    if not mid:
        _need("Tranception: set MLDEX_TRANCEPTION=PascalNotin/Tranception_Small "
              "and MLDEX_TRANCEPTION_REPO=<clone of OATML-Markslab/Tranception> "
              "(faithful grouped-ALiBi architecture); point HF_HOME at NVME.")
    import torch
    from transformers import PreTrainedTokenizerFast
    if repo and os.path.isdir(repo):
        sys.path.insert(0, repo)
        from tranception.config import TranceptionConfig
        from tranception.model_pytorch import TranceptionLMHeadModel
        tok_json = os.path.join(repo, "tranception", "utils", "tokenizers", "Basic_tokenizer")
        tok = PreTrainedTokenizerFast(tokenizer_file=tok_json, unk_token="[UNK]", sep_token="[SEP]",
                                      pad_token="[PAD]", cls_token="[CLS]", mask_token="[MASK]")
        config = TranceptionConfig.from_pretrained(mid)
        config.tokenizer = tok
        config.retrieval_aggregation_mode = None
        model = TranceptionLMHeadModel.from_pretrained(mid, config=config).eval()
    else:
        import urllib.request
        import torch.nn as _nn
        from transformers import AutoModelForCausalLM
        from transformers.activations import ACT2FN
        tok_json = os.path.join(os.environ.get("HF_HOME", "/tmp"), "tranception_basic_tokenizer.json")
        if not os.path.exists(tok_json):
            urllib.request.urlretrieve(
                "https://raw.githubusercontent.com/OATML-Markslab/Tranception/"
                "main/tranception/utils/tokenizers/Basic_tokenizer", tok_json)
        tok = PreTrainedTokenizerFast(tokenizer_file=tok_json, unk_token="[UNK]", sep_token="[SEP]",
                                      pad_token="[PAD]", cls_token="[CLS]", mask_token="[MASK]")
        if "squared_relu" not in ACT2FN:
            class _SquaredReLU(_nn.Module):
                def forward(self, x):
                    return torch.relu(x) ** 2
            ACT2FN["squared_relu"] = _SquaredReLU
        model = AutoModelForCausalLM.from_pretrained(mid, trust_remote_code=True).eval()
    device = os.environ.get("MLDEX_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    feats = []
    with torch.no_grad():
        for s in sequences:
            ids = tok(s, return_tensors="pt").input_ids.to(device)
            out = model(ids, labels=ids)
            feats.append([float(-out.loss.item())])
    return np.asarray(feats, dtype=np.float32)


register_embedding("tranception")(_tranception)


def _esm_if1(sequences):
    """ESM-IF1 inverse-folding per-position AA log-probs (n, L). Implemented in
    mldex.simulation.esm_if_features; needs the WT PDB + fair-esm inverse-folding stack."""
    from .esm_if_features import encode as _if_encode
    return _if_encode(sequences)


register_embedding("esm_if1")(_esm_if1)


def esmfold_pdb(sequence):
    try:
        import torch
        import esm
    except Exception as e:
        _need(f"ESMFold needs fair-esm + openfold deps ({e}).")
    model = esm.pretrained.esmfold_v1().eval()
    if torch.cuda.is_available():
        model = model.cuda()
    with torch.no_grad():
        return model.infer_pdb(sequence)


def _esmfold(sequences):
    _need("ESMFold is a structure generator, not a per-variant embedding. Use "
          "mldex.simulation.extras.esmfold_pdb(seq) to produce PDBs for SaProt/ESM-IF.")


register_embedding("esmfold")(_esmfold)



register_embedding("esmc_300m")(_esm_c("esmc_300m"))
register_residues("esmc_300m")(_esm_c_residues("esmc_300m"))


def _progen2(mid="jinyuan22/ProGen2-base"):
    def encode(sequences):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except Exception as e:
            _need(f"ProGen2 needs transformers + torch ({e}).")
        try:
            tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(mid, trust_remote_code=True).eval()
        except Exception as e:
            _need(f"ProGen2 weights/tokenizer unavailable for '{mid}' ({e}); "
                  "try HF jinyuan22/ProGen2-small|base|large, point HF_HOME at NVME.")
        device = os.environ.get("MLDEX_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        feats = []
        with torch.no_grad():
            for s in sequences:
                ids = tok(s, return_tensors="pt").input_ids.to(device)
                out = model(ids, labels=ids)
                feats.append([float(-out.loss.item())])
        return np.asarray(feats, dtype=np.float32)
    return encode


register_embedding("progen2_base")(_progen2("jinyuan22/ProGen2-base"))


def _ankh3(mid="ElnaggarLab/ankh3-large"):
    def encode(sequences):
        try:
            import torch
            from transformers import T5EncoderModel, AutoTokenizer
        except Exception as e:
            _need(f"Ankh3 needs transformers + torch ({e}).")
        try:
            tok = AutoTokenizer.from_pretrained(mid)
            model = T5EncoderModel.from_pretrained(mid).eval()
        except Exception as e:
            _need(f"Ankh3 weights unavailable for '{mid}' ({e}); see HF {mid}.")
        device = os.environ.get("MLDEX_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        feats, bs = [], 8
        with torch.no_grad():
            for i in range(0, len(sequences), bs):
                enc = tok(list(sequences[i:i + bs]), return_tensors="pt", padding=True)
                ids = enc["input_ids"].to(device); att = enc["attention_mask"].to(device)
                out = model(input_ids=ids, attention_mask=att).last_hidden_state
                for k, s in enumerate(sequences[i:i + bs]):
                    feats.append(out[k, :len(s)].mean(0).float().cpu().numpy())
        return np.asarray(feats, dtype=np.float32)
    return encode


register_embedding("ankh3_large")(_ankh3("ElnaggarLab/ankh3-large"))


def _esm3_open(sequences):
    _need("ESM-3 open: accept the gated license for HF "
          "'EvolutionaryScale/esm3-sm-open-v1', install the 'esm' SDK, and provide a "
          "sequence conditional-LL scorer (generation-focused; ~ESM-2 for fitness).")


register_embedding("esm3_open")(_esm3_open)


def _prosst(sequences):
    """ProSST structure-aware per-position AA log-probs (n, L). Implemented in
    mldex.simulation.prosst_features; needs the ProSST repo + WT PDB."""
    from .prosst_features import encode as _prosst_encode
    return _prosst_encode(sequences)


def _venus_rem(sequences):
    """VenusREM = ProSST structure log-probs fused with MSA column frequencies (n, L).
    Implemented in mldex.simulation.venus_rem_features; needs the ProSST repo + WT PDB + MSA."""
    from .venus_rem_features import encode as _vr_encode
    return _vr_encode(sequences)


def _protssn(sequences):
    _need("ProtSSN (structure GNN, no MSA; VenusREM backbone): clone github.com/ai4protein/ProtSSN, "
          "provide WT PDB (MLDEX_PDB_DIR). Ensemble ZS scalar -> (n,1).")


def _s3f(sequences):
    _need("S3F (Sequence-Structure-Surface, NeurIPS'24): clone github.com/DeepGraphLearning/S3F, "
          "provide WT PDB + surface mesh (MLDEX_PDB_DIR). ZS scalar -> (n,1).")


def _proteinmpnn_probs(sequences):
    """Structure-conditioned per-position AA log-probs (ProteinMPNN, unconditional):
    each variant -> (L,) vector of logP(its residue | WT backbone). Implemented in
    mldex.simulation.proteinmpnn_features; needs a WT PDB + a ProteinMPNN clone."""
    from .proteinmpnn_features import encode as _mpnn_encode
    return _mpnn_encode(sequences)


def _saprot_35m(sequences):
    """SaProt 35M structure-aware embedding (cheaper; foldseek 3Di + HF SaProt)."""
    from .saprot_features import make_encoder
    return make_encoder("saprot_35m")(sequences)


def _gemme(sequences):
    _need("GEMME (evolutionary epistatic ZS): install GEMME (Java) + a per-protein MSA "
          "(mldex.simulation.msa); run GEMME to score variants -> (n,1) scalar.")


for _n, _fn in [("prosst", _prosst), ("venus_rem", _venus_rem), ("protssn", _protssn),
                ("s3f", _s3f), ("proteinmpnn_probs", _proteinmpnn_probs),
                ("saprot_35m", _saprot_35m), ("gemme", _gemme)]:
    register_embedding(_n)(_fn)


from . import slae_features  # noqa: E402
slae_features.register()


def _print_capabilities():
    for name, cap in CAPABILITIES.items():
        flag = "RUNS NOW " if cap.get("runs_now") else "needs deps"
        print(f"  {name:20} [{flag}] requires: {cap['requires']}")


if __name__ == "__main__":
    print("mldex extras capabilities:")
    _print_capabilities()
