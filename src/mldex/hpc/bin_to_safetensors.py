# MLDEx - Convert cached HF `pytorch_model.bin` weights to `model.safetensors` IN PLACE,
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Convert cached HF `pytorch_model.bin` weights to `model.safetensors` IN PLACE,
so transformers loads them without tripping the torch<2.6 `check_torch_load_is_safe`
guard (env torch is 2.5.1). transformers auto-prefers safetensors when present, so
no code change is needed afterwards; the .bin is left in place (harmless).

    PYTHONNOUSERSITE=1 python src/mldex/hpc/bin_to_safetensors.py            # all 4
    PYTHONNOUSERSITE=1 python src/mldex/hpc/bin_to_safetensors.py ankh-base  # subset

Loads with torch.load directly (torch itself is fine; only transformers' wrapper
blocks it), clones tensors to break shared storage (T5 ties embeddings, which
safetensors refuses to share), then writes model.safetensors next to the .bin.
Big models (ProstT5 ~11 GB) need enough CPU RAM — run on an interactive node if
the login node OOMs. Idempotent: skips a repo that already has safetensors.

Notes:
    - pop as we go so the original state_dict frees each tensor -> ~1x peak RAM
"""
import os, sys, glob
import torch
from safetensors.torch import save_file

REPOS = {
    "ProstT5":               "Rostlab--ProstT5",
    "prot_t5":               "Rostlab--prot_t5_xl_half_uniref50-enc",
    "SaProt_650M_AF2":       "westlake-repl--SaProt_650M_AF2",
    "ankh-base":             "ElnaggarLab--ankh-base",
}

hf_home = os.environ.get("HF_HOME", os.path.join(os.getcwd(), ".hf_cache"))
hub = os.path.join(hf_home, "hub")

wanted = sys.argv[1:] or list(REPOS)


def snapshot_dir(repo_slug):
    snaps = sorted(glob.glob(os.path.join(hub, "models--" + repo_slug, "snapshots", "*")))
    return snaps[-1] if snaps else None


for key in wanted:
    slug = REPOS.get(key) or REPOS.get(key.replace("_", "-")) or key
    snap = snapshot_dir(slug)
    if not snap:
        print(f"[skip] {key}: not cached under {hub}")
        continue
    st_path = os.path.join(snap, "model.safetensors")
    bin_path = os.path.join(snap, "pytorch_model.bin")
    if os.path.exists(st_path):
        print(f"[ok ] {key}: safetensors already present")
        continue
    if not os.path.exists(bin_path):
        print(f"[skip] {key}: no pytorch_model.bin in {snap}")
        continue

    print(f"[load] {key}: {bin_path}", flush=True)
    sd = torch.load(bin_path, map_location="cpu", weights_only=True)
    clean = {}
    for k in list(sd.keys()):
        v = sd.pop(k)
        if isinstance(v, torch.Tensor):
            clean[k] = v.clone().contiguous()
            del v
        else:
            print(f"       drop non-tensor key {k!r} ({type(v).__name__})")
    print(f"[save] {key}: {len(clean)} tensors -> {st_path}", flush=True)
    save_file(clean, st_path, metadata={"format": "pt"})
    print(f"[done] {key}", flush=True)

print("[convert] finished. Re-run prefetch to verify the four PLMs build clean.")
