# MLDEx - SLAE all-atom structure embeddings for mldex
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""SLAE all-atom structure embeddings for mldex.

SLAE (Strictly Local All-atom Environment, bioRxiv 2025.10.03.680398,
github.com/ProteinDesignLab/SLAE, Apache-2.0) encodes each residue's local
atomic environment into a 128-d vector from full-atom coordinates.

All-atom => no cheap identity-swap (a mutation X->Y changes the side-chain atoms).
Per variant we build the mutant side chains with FASPR on the WT backbone (no
backbone relaxation = "B1"), then run SLAE and take the per-residue 128-d vectors.
SLAE is strictly local, so:
  * pooled ``slae``  = mean over residues,
  * ``site:slae`` / ``delta:slae`` (mldex.simulation.pooling) use the mutated positions.

Real SLAE API (verified on the cloned repo):
  encoder, _ = SLAE.load_autoencoder(ckpt, device=...)          # returns a tuple
  dm = PDBDataModule(pdb_dir, processed_dir, inference_only=True, batch_size=1)
  dm.setup(stage="lazy_init"); feat = ProteinGraphFeaturizer(radius=8.0, use_atom37=True)
  for b in dm.inference_dataloader():
      b = feat(b.to(device))                                    # builds edge_index
      emb = SLAE.encode(encoder, b)["residue_embedding"]        # (N_res, 128); b.id = code

Env (set by src/mldex/env/setup_slae.sh):
  MLDEX_SLAE_CKPT   checkpoints/autoencoder_pdb.ckpt
  MLDEX_FASPR       compiled FASPR binary
  MLDEX_DATASET     dataset name (set by data.encode_cached) -> WT PDB
  MLDEX_SLAE_CROP_A crop radius (A) around mutations before encoding (0=whole; default 15)
  MLDEX_SLAE_NJOBS  CPU workers for the FASPR step (default: allocated cores)
  MLDEX_SLAE_CHUNK  variants per encode dir (default 128)

Runs only in the separate SLAE env; the CPU sweep just reads the cached .npz.
Any missing piece raises a clear error; the campaign records a skip.

Notes:
    - FASPR: build full-atom side chains for a target sequence on the WT backbone
    - mutable latch: parallel pre-featurization is disabled after its first failure
"""
import os
import subprocess
import tempfile

import numpy as np

_MODEL = {}
_WT = {}


def _wt_context(ds):
    if ds not in _WT:
        from .structures import pdb_path
        from .msa import wt_sequence
        pdb = pdb_path(ds)
        if not os.path.exists(pdb):
            raise RuntimeError(f"slae needs the WT PDB at structures/pdb/{ds}.pdb")
        _WT[ds] = (pdb, wt_sequence(ds))
    return _WT[ds]


def _faspr_bin():
    b = os.environ.get("MLDEX_FASPR")
    if not b or not os.path.exists(b):
        raise RuntimeError("slae needs the FASPR binary via MLDEX_FASPR "
                           "(built by src/mldex/env/setup_slae.sh).")
    return b


def _renumber_atoms(pdb):
    """Rewrite ATOM/HETATM serials 1..N. FASPR resets serials per residue, which
    SLAE/atomworks rejects with 'Atom IDs are not strictly increasing'. (A later
    crop keeps a subset of these -> still strictly increasing, gaps are fine.)"""
    with open(pdb) as f:
        raw = f.readlines()
    n = 0
    with open(pdb, "w") as f:
        for line in raw:
            if line.startswith(("ATOM", "HETATM")):
                n += 1
                line = line[:6] + f"{n:>5}" + line[11:]
            f.write(line)


def _faspr_build(wt_pdb, seq, out_pdb):
    """Repack side chains for `seq` on the WT backbone (fixed backbone = B1)."""
    faspr = _faspr_bin()
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as sf:
        sf.write(seq.strip() + "\n")
        seqfile = sf.name
    try:
        subprocess.run([faspr, "-i", wt_pdb, "-o", out_pdb, "-s", seqfile],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    finally:
        os.unlink(seqfile)
    _renumber_atoms(out_pdb)
    return out_pdb


def _mutated_positions(seq, wt):
    return [i for i in range(min(len(seq), len(wt))) if seq[i] != wt[i]]


def _idx_to_code(i):
    """Base-26 letters-only code (e.g. 0->'va', 26->'vaa'). SLAE's loader reads
    trailing DIGITS in a pdb_code as a PDB model number ('given model N does not
    exist'), so variant codes must be digit-free."""
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(97 + r) + s
    return "v" + s


def _ca_coords(pdb):
    import numpy as _np
    ca = {}
    with open(pdb) as fh:
        for line in fh:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                ca[int(line[22:26])] = _np.array(
                    [float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return ca


def _crop_resnums(muts0, radius_a, ca):
    """Resnums (1-based) within radius_a of any mutated position (by CA distance)."""
    import numpy as _np
    mut_ca = [ca[i + 1] for i in muts0 if (i + 1) in ca]
    keep = set(i + 1 for i in muts0)
    for ri, c in ca.items():
        if any(_np.linalg.norm(c - m) <= radius_a for m in mut_ca):
            keep.add(ri)
    return keep


def _crop_pdb(in_pdb, out_pdb, keep_resnums):
    """Write only residues in keep_resnums (1-based); return sorted kept resnums."""
    keep = set(keep_resnums)
    kept = []
    with open(in_pdb) as fi, open(out_pdb, "w") as fo:
        for line in fi:
            if line.startswith(("ATOM", "HETATM")):
                if int(line[22:26]) not in keep:
                    continue
                kept.append(int(line[22:26]))
            fo.write(line)
    return sorted(set(kept))


def _load_slae():
    """Load the SLAE encoder + featurizer once. Returns (encoder, featurizer, device).
    
    Notes:
        - Concurrent GPU shards torch.load the same 842MB ckpt off Lustre at once;
        - It is transient -> retry a few times with backoff before giving up.
    """
    ckpt = os.environ.get("MLDEX_SLAE_CKPT")
    if not ckpt or not os.path.exists(ckpt):
        raise RuntimeError("slae needs MLDEX_SLAE_CKPT (autoencoder_pdb.ckpt).")
    if ckpt not in _MODEL:
        import time as _time
        import torch
        import SLAE
        from SLAE.features.graph_featurizer import ProteinGraphFeaturizer
        device = "cuda" if torch.cuda.is_available() else "cpu"
        for _try in range(5):
            try:
                encoder, _ = SLAE.load_autoencoder(ckpt, device=device)
                break
            except RuntimeError as e:
                if "read failed" not in str(e) and "PytorchStreamReader" not in str(e):
                    raise
                if _try == 4:
                    raise
                _time.sleep(3 * (_try + 1))
        featurizer = ProteinGraphFeaturizer(radius=8.0, use_atom37=True)
        _MODEL[ckpt] = (encoder, featurizer, device)
    return _MODEL[ckpt]


_PARALLEL_PREPROCESS = [True]


def _preprocess_slice(codes, pdb_dir, proc):
    """Construct a ProteinDataset over `codes` to trigger process() -> writes one
    <code>.pt per structure into the shared `proc` dir. Runs in a loky worker so the
    serial atomworks parse is spread across cores. Returns count (result unused)."""
    import SLAE
    SLAE.ProteinDataset(pdb_codes=list(codes), pdb_dir=pdb_dir,
                        processed_dir=proc, in_memory=False, format="pdb")
    return len(codes)


def _encode_dir_once(pdb_dir):
    """Encode every *.pdb in pdb_dir -> {code(str): (N_res, 128) float32}, GPU-batched.

    Uses ProteinDataset + ProteinDataLoader (PDBDataModule mishandles some inputs
    with a spurious 'file has 0 models' error; ProteinDataset with explicit codes
    does not). Batches MLDEX_SLAE_BATCH (default 16) structures per forward and
    splits residue_embedding by `b.residue_batch` (per-residue graph index) + `b.id`.
    The processed_dir (torch-saved .pt graph cache) is REMOVED afterwards — over a
    big library this is called hundreds of times and the dirs would otherwise leak.
    
    Notes:
        - one core (~8/s) while the GPU idles behind it — the throughput bottleneck.
        - the main pass below then finds every .pt cached and only does GPU encode.
        - segfault/OOM on some nodes. If the first attempt fails, latch it off and
        - fall back to SLAE's own serial process() for the rest of the run.
    """
    import glob
    import shutil
    import torch
    import SLAE
    encoder, featurizer, device = _load_slae()
    codes = [os.path.splitext(os.path.basename(p))[0]
             for p in sorted(glob.glob(os.path.join(pdb_dir, "*.pdb")))]
    if not codes:
        return {}
    bs = max(1, int(os.environ.get("MLDEX_SLAE_BATCH", "16")))
    proc = tempfile.mkdtemp()
    try:
        nj = _njobs()
        if _PARALLEL_PREPROCESS[0] and nj > 1 and len(codes) > nj:
            try:
                from joblib import Parallel, delayed
                slices = [codes[k::nj] for k in range(nj)]
                Parallel(n_jobs=nj, backend="loky")(
                    delayed(_preprocess_slice)(sl, pdb_dir, proc) for sl in slices if sl)
            except Exception:
                _PARALLEL_PREPROCESS[0] = False
        ds = SLAE.ProteinDataset(pdb_codes=codes, pdb_dir=pdb_dir,
                                 processed_dir=proc, in_memory=False, format="pdb")
        loader = SLAE.ProteinDataLoader(ds, batch_size=bs)
        out = {}
        with torch.no_grad():
            for b in loader:
                b = featurizer(b.to(device))
                emb = SLAE.encode(encoder, b)["residue_embedding"].float().cpu().numpy()
                ids = b.id if isinstance(b.id, (list, tuple)) else [b.id]
                rb = b.residue_batch.cpu().numpy()
                for gi, code in enumerate(ids):
                    out[str(code)] = emb[rb == gi]
        return out
    finally:
        shutil.rmtree(proc, ignore_errors=True)


def _encode_dir(pdb_dir):
    """`_encode_dir_once` with a retry on transient torch.load failures.

    Under concurrent multi-shard Lustre I/O the ProteinDataset processed-`.pt`
    read intermittently throws `UnpicklingError: load persistent id ...` or
    `PytorchStreamReader ... file read failed` — a torn read, not a data bug.
    Retry with a fresh processed_dir a few times before giving up so one bad
    read does not abort a whole 50k-variant encode.
    """
    import time as _time
    for _try in range(4):
        try:
            return _encode_dir_once(pdb_dir)
        except Exception as e:
            msg = str(e)
            transient = ("persistent id" in msg or "read failed" in msg
                         or "PytorchStreamReader" in msg or "UnpicklingError" in msg
                         or "invalid load key" in msg)
            if not transient or _try == 3:
                raise
            _time.sleep(2 * (_try + 1))


def _njobs():
    n = os.environ.get("MLDEX_SLAE_NJOBS")
    if n:
        return int(n)
    try:
        return max(1, len(os.sched_getaffinity(0)) - 1)
    except Exception:
        return max(1, (os.cpu_count() or 2) - 1)


def slae_residues(sequences):
    """Generator: per-variant (L,128) SLAE per-residue reps, in input order.

    Per chunk: FASPR-build (+crop) each mutant in parallel across cores (streaming,
    no barrier -> keeps CPU busy, the same lesson as the main sweep), then SLAE-encode
    the whole chunk's dir on GPU. The WT reference is encoded once; unchanged positions
    reuse it, so only the mutation neighborhood is recomputed.
    
    Notes:
        - crop default OFF: cropping to a spatial ball around the mutation makes
          atomworks
        - fake backbone bonds that corrupt SLAE's local env. Full-structure encode is
          correct;
        - these proteins are small (49-238 res). Crop is experimental until fixed
          properly.
    """
    from joblib import Parallel, delayed
    ds = os.environ.get("MLDEX_DATASET")
    if not ds:
        raise RuntimeError("slae needs MLDEX_DATASET (set by data.encode_cached).")
    wt_pdb, wt_seq = _wt_context(ds)
    crop_a = float(os.environ.get("MLDEX_SLAE_CROP_A", "0") or 0)
    chunk = int(os.environ.get("MLDEX_SLAE_CHUNK", "128"))
    wt_ca = _ca_coords(wt_pdb) if crop_a > 0 else None

    with tempfile.TemporaryDirectory() as wtd:
        _faspr_build(wt_pdb, wt_seq, os.path.join(wtd, "WT.pdb"))
        wt_res = _encode_dir(wtd)["WT"]

    seqs = list(sequences)
    L = len(wt_res)

    def build_one(idx, s, d):
        """FASPR (+crop) one variant into d/v<idx>.pdb; return (idx, muts0, kept).
        Code is prefixed 'v' (NON-numeric): a numeric pdb code is misread as a PDB
        MODEL number by the loader ('given model N does not exist')."""
        muts0 = _mutated_positions(s, wt_seq)
        if not muts0:
            return (idx, muts0, None)
        pdb = os.path.join(d, f"{_idx_to_code(idx)}.pdb")
        _faspr_build(wt_pdb, s, pdb)
        kept = None
        if crop_a > 0:
            keep = _crop_resnums(muts0, crop_a, wt_ca)
            kept = _crop_pdb(pdb, pdb, keep)
        return (idx, muts0, kept)

    for c0 in range(0, len(seqs), chunk):
        block = list(range(c0, min(c0 + chunk, len(seqs))))
        with tempfile.TemporaryDirectory() as d:
            metas = Parallel(n_jobs=_njobs(), backend="loky", return_as="generator",
                             batch_size=1)(
                delayed(build_one)(i, seqs[i], d) for i in block)
            meta = {i: (m, k) for (i, m, k) in metas}
            enc = _encode_dir(d) if any(meta[i][0] for i in block) else {}
            for i in block:
                muts0, kept = meta[i]
                out = wt_res.copy()
                code = _idx_to_code(i)
                if muts0 and code in enc:
                    emb = enc[code]
                    if kept is not None:
                        pos = {rn: k for k, rn in enumerate(kept)}
                        for j in muts0:
                            if (j + 1) in pos and pos[j + 1] < len(emb):
                                out[j] = emb[pos[j + 1]]
                    else:
                        for j in muts0:
                            if j < len(emb):
                                out[j] = emb[j]
                yield np.asarray(out, dtype=np.float32)


def slae_encode(sequences):
    """Pooled (mean-over-residues) SLAE embedding -> (n, 128)."""
    return np.asarray([r.mean(0) for r in slae_residues(sequences)], dtype=np.float32)


def register():
    """Register `slae` (pooled) + its residue provider; pooling.py then exposes
    `site:slae` / `delta:slae`. Called from extras.py."""
    from .embeddings import register_embedding, register_residues
    register_embedding("slae")(slae_encode)
    register_residues("slae")(slae_residues)
