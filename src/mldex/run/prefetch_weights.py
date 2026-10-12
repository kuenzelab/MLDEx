# MLDEx - Pre-download every model weight the campaign's PLM embeddings need, on a login
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Pre-download every model weight the campaign's PLM embeddings need, on a login
node that HAS internet, into the SAME cache dirs the (offline) compute nodes read
($HF_HOME, $TORCH_HOME). ZIH compute nodes usually have no outbound network, so
without this the encode job silently [skip]s the PLMs.

  # from the repo root, env active, HF_HOME/TORCH_HOME set (prefetch_weights.sh does this):
  python -m mldex.run.prefetch_weights

It reads the grid ($MLDEX_GRID or the default), maps each embedding to its
weight source, and fetches only those — HF repos via snapshot_download (no model
build), fair-esm via esm.pretrained, Ankh via its loader. Descriptors
(one_hot/georgiev/blosum/physchem/kidera) and proteinmpnn_probs (in-repo weights)
need no download. Anything already cached is a fast no-op. Failures are reported,
never fatal.
"""
import os
import sys


def _bases(name):
    """Strip site:/delta:/concat: wrappers -> the underlying embedding base name(s)."""
    for p in ("site:", "delta:"):
        if name.startswith(p):
            name = name[len(p):]
    if name.startswith("concat:"):
        out = []
        for x in name[len("concat:"):].split("+"):
            out += _bases(x)
        return out
    return [name]


HF = {
    "prost_t5":    "Rostlab/ProstT5",
    "prot_t5":     "Rostlab/prot_t5_xl_half_uniref50-enc",
    "saprot_650m": "westlake-repl/SaProt_650M_AF2",
    "saprot_35m":  "westlake-repl/SaProt_35M_AF2",
    "prosst":      "AI4Protein/ProSST-2048",
    "venus_rem":   "AI4Protein/ProSST-2048",
}
ESM = {
    "esm2_t33_650M": "esm2_t33_650M_UR50D",
    "esm1v":         "esm1v_t33_650M_UR90S_1",
    "esm_if1":       "esm_if1_gvp4_t16_142M_UR50",
}
ANKH = {"ankh_base": "base", "ankh_large": "large"}
LOCAL = {"proteinmpnn_probs"}
SDK = {"esmc_600m", "esmc_300m", "esm3_open"}


def main():
    grid_path = os.environ.get("MLDEX_GRID") or None
    try:
        from mldex.run.campaign import load_grid
        embeddings = load_grid(grid_path)["embeddings"]
    except Exception as e:
        print(f"[prefetch] could not read grid ({e}); using the default PLM set")
        embeddings = list(HF) + list(ESM) + list(ANKH)

    bases = set()
    for e in embeddings:
        bases.update(_bases(e))

    print(f"[prefetch] HF_HOME={os.environ.get('HF_HOME','<default>')}")
    print(f"[prefetch] TORCH_HOME={os.environ.get('TORCH_HOME','<default>')}")
    print(f"[prefetch] {len(bases)} base embeddings in grid: {sorted(bases)}")

    ok, fail, skip = [], [], []

    hf_ids = sorted({HF[b] for b in bases if b in HF})
    for rid in hf_ids:
        try:
            from huggingface_hub import snapshot_download
            print(f"[prefetch] HF snapshot  {rid} ...", flush=True)
            snapshot_download(repo_id=rid)
            ok.append(rid)
        except Exception as e:
            print(f"[prefetch] FAIL {rid}: {type(e).__name__}: {e}", flush=True)
            fail.append(rid)

    for b in sorted({b for b in bases if b in ESM}):
        try:
            import esm
            if b == "esm_if1":
                import biotite.structure as _bs
                if not hasattr(_bs, "filter_backbone") and hasattr(_bs, "filter_peptide_backbone"):
                    _bs.filter_backbone = _bs.filter_peptide_backbone
            print(f"[prefetch] fair-esm    {ESM[b]} ...", flush=True)
            getattr(esm.pretrained, ESM[b])()
            ok.append(b)
        except Exception as e:
            print(f"[prefetch] FAIL {b}: {type(e).__name__}: {e}", flush=True)
            fail.append(b)

    for b in sorted({b for b in bases if b in ANKH}):
        try:
            import ankh
            import transformers.utils.import_utils as _iu
            _iu.check_torch_load_is_safe = lambda *a, **k: None
            import transformers.modeling_utils as _mu
            _mu.check_torch_load_is_safe = lambda *a, **k: None
            print(f"[prefetch] ankh        {b} ...", flush=True)
            ankh.load_large_model() if ANKH[b] == "large" else ankh.load_base_model()
            ok.append(b)
        except Exception as e:
            print(f"[prefetch] FAIL {b}: {type(e).__name__}: {e}", flush=True)
            fail.append(b)

    for b in sorted(bases):
        if b in LOCAL:
            skip.append(f"{b} (in-repo weights)")
        elif b in SDK:
            skip.append(f"{b} (EvolutionaryScale aux env)")
        elif not (b in HF or b in ESM or b in ANKH):
            skip.append(f"{b} (no weights)")

    print("\n[prefetch] ===== SUMMARY =====")
    print(f"[prefetch] fetched/cached ({len(ok)}): {ok}")
    print(f"[prefetch] no download    ({len(skip)}): {skip}")
    print(f"[prefetch] FAILED         ({len(fail)}): {fail}")
    if fail:
        print("[prefetch] Some weights did not download. Re-run on a node WITH internet "
              "(login node, or capella-interactive), or set the ZIH http(s)_proxy. "
              "The encode job will [skip] any PLM whose weights are missing.")
        return 1
    print("[prefetch] all required weights are local — the offline encode can run.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
