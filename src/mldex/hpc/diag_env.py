# MLDEx - One-shot env diagnostic for the mldex weight-loading failures
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""One-shot env diagnostic for the mldex weight-loading failures.
Run from the repo root, env active:

    PYTHONNOUSERSITE=1 python src/mldex/hpc/diag_env.py

Writes everything to src/mldex/hpc/diag_env.log (and prints it too), so no
copy/paste of long commands or of the output is needed.

Notes:
    - --- does transformers see torch >= 2.6? (drives the ValueError guard) ---
"""
import os, sys, glob, importlib.metadata as md

LOG = os.path.join(os.path.dirname(__file__), "diag_env.log")
_lines = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _lines.append(s)


p("=== mldex env diagnostic ===")
p("python exe   :", sys.executable)
p("PYTHONNOUSERSITE:", os.environ.get("PYTHONNOUSERSITE"))
p("sys.path[0:6]:", sys.path[:6])

try:
    import torch
    p("torch runtime:", torch.__version__)
    p("torch file   :", torch.__file__)
except Exception as e:
    p("torch import ERR:", type(e).__name__, e)

for pkg in ("torch", "transformers", "safetensors"):
    try:
        p(f"meta {pkg:12s}:", md.version(pkg))
    except Exception as e:
        p(f"meta {pkg:12s} ERR:", type(e).__name__, e)

try:
    from transformers.utils.import_utils import is_torch_greater_or_equal as g
    p("tf is_torch>=2.6 :", g("2.6"))
except Exception as e:
    p("tf version-check ERR:", type(e).__name__, e)

hf_home = os.environ.get("HF_HOME", os.path.join(os.getcwd(), ".hf_cache"))
p("HF_HOME      :", hf_home)
hub = os.path.join(hf_home, "hub")
repos = ["Rostlab--ProstT5", "Rostlab--prot_t5_xl_half_uniref50-enc",
         "westlake-repl--SaProt_650M_AF2", "AI4Protein--ProSST-2048",
         "ElnaggarLab--ankh-base"]
for r in repos:
    base = os.path.join(hub, "models--" + r, "snapshots")
    snaps = sorted(glob.glob(os.path.join(base, "*")))
    if not snaps:
        p(f"cache {r:38s}: <not cached>")
        continue
    files = sorted(os.path.basename(f) for f in glob.glob(os.path.join(snaps[-1], "*")))
    has_st = any(f.endswith(".safetensors") for f in files)
    has_bin = any(f.endswith(".bin") for f in files)
    p(f"cache {r:38s}: safetensors={has_st} bin={has_bin}  files={files}")

with open(LOG, "w") as fh:
    fh.write("\n".join(_lines) + "\n")
p("")
p("[diag] wrote", LOG)
