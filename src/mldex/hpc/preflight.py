# MLDEx - Preflight: report which grid embeddings/regressors will RUN vs SKIP in the
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Preflight: report which grid embeddings/regressors will RUN vs SKIP in the
current environment, WITHOUT downloading any model weights. Lets you confirm what
a campaign will actually produce before submitting it.

Probes cheap signals only: python imports, the foldseek binary, and the presence
of the provisioned structure/MSA files + the ProteinMPNN clone. Weight downloads
happen later in the encode step (and skip gracefully if they fail).
"""
import importlib
import os
import shutil

from ..simulation.data import DATA_DIR  # noqa: F401  (ensures package import path is set)


def _has_module(name):
    try:
        importlib.import_module(name)
        return True
    except Exception:
        return False


def _has_esm_sdk():
    """EvolutionaryScale esm SDK (ESM-C/ESM-3) — distinct from fair-esm."""
    try:
        importlib.import_module("esm.models.esmc")
        return True
    except Exception:
        return False


def _has_fair_esm():
    try:
        esm = importlib.import_module("esm")
        return hasattr(esm, "pretrained") and hasattr(esm.pretrained, "esm2_t33_650M_UR50D")
    except Exception:
        return False


def environment():
    from ..simulation.structures import PDB_DIR, MSA_DIR
    from ..simulation.proteinmpnn_features import _repo_dir
    return {
        "torch": _has_module("torch"),
        "fair_esm": _has_fair_esm(),
        "torch_scatter": _has_module("torch_scatter"),
        "esm_sdk": _has_esm_sdk(),
        "transformers": _has_module("transformers"),
        "ankh": _has_module("ankh"),
        "foldseek": shutil.which("foldseek") is not None,
        "faspr": bool(_faspr()),
        "proteinmpnn_repo": os.path.isdir(_repo_dir()),
        "prosst_repo": os.path.isdir(os.environ.get("MLDEX_PROSST_DIR") or os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "tools", "ProSST")),
        "pdb_dir": PDB_DIR,
        "msa_dir": MSA_DIR,
        "regressors": {r: _has_module(r) for r in ("xgboost", "lightgbm", "catboost")},
    }


def _base(name):
    """Strip meta prefixes (site:/delta:/aug:/concat:) to the underlying base."""
    for p in ("site:", "delta:"):
        if name.startswith(p):
            return name[len(p):]
    if name.startswith("aug:") or name.startswith("concat:"):
        body = name.split(":", 1)[1]
        parts = body.replace("onehot", "one_hot").replace("+", " ").split()
        return parts[-1]
    return name


_REQ = {
    **{d: "cheap" for d in ("one_hot", "georgiev", "blosum45", "blosum50", "blosum62",
                            "blosum80", "blosum90", "integer", "physchem", "kidera")},
    "esm2_t33_650M": "fair_esm", "esm1v": "fair_esm",
    "prot_t5": "t5", "prost_t5": "t5",
    "ankh_base": "ankh", "ankh_large": "ankh", "ankh3_large": "transformers",
    "progen2_base": "transformers",
    "esmc_600m": "esm_sdk", "esmc_300m": "esm_sdk",
    "saprot_650m": "saprot", "saprot_35m": "saprot",
    "proteinmpnn_probs": "proteinmpnn",
    "esm_if1": "esm_if", "prosst": "prosst", "venus_rem": "venus",
    "slae": "slae",
    "msa_transformer": "msa", "tranception": "msa",
    "protssn": "not_impl", "s3f": "not_impl", "gemme": "not_impl", "esm3_open": "not_impl",
    "esmfold": "na",
}


def _faspr():
    """Path to the FASPR binary, or None. Accepts MLDEX_ and legacy MLDEX_ spellings."""
    import shutil as _sh
    for v in ("MLDEX_FASPR", "MLDEX_FASPR"):
        p = os.environ.get(v)
        if p and os.path.isfile(p) and os.access(p, os.X_OK):
            return p
        if p and os.path.isdir(p):
            cand = os.path.join(p, "FASPR")
            if os.path.isfile(cand) and os.access(cand, os.X_OK):
                return cand
    return _sh.which("FASPR")


def _cached(emb, datasets) -> bool:
    """True when every library already has this representation on disk.

    A cached matrix needs no encoder. ESM-C is the case that matters: its SDK cannot share
    an environment with fair-esm, so it is encoded from envs/esmc and the sweep then reads
    the .npy like any other cache without importing `esm`. Reporting it as unrunnable
    because the SDK is absent from the SWEEP environment would be wrong, and would push
    someone into merging two environments that genuinely conflict.
    """
    from ..simulation.data import CACHE_DIR
    return bool(datasets) and all(
        os.path.exists(os.path.join(CACHE_DIR, f"{d}__{emb.replace(':', '_')}.X.npy"))
        for d in datasets)


def _runnable(emb, env, datasets):
    if _cached(emb, datasets):
        return True, "cached"
    key = _REQ.get(_base(emb), "unknown")
    def pdbs():
        return all(os.path.exists(os.path.join(env["pdb_dir"], f"{d}.pdb")) for d in datasets)
    def msas():
        from ..simulation.structures import msa_path
        return all(os.path.exists(msa_path(d)) for d in datasets)
    checks = {
        "cheap": (True, "descriptor (cpu)"),
        "fair_esm": (env["fair_esm"], "needs fair-esm"),
        "esm_if": (env["fair_esm"] and env["torch_scatter"] and pdbs(),
                   "needs fair-esm + torch_scatter + PDBs"),
        "t5": (env["transformers"], "needs transformers"),
        "ankh": (env["ankh"], "needs `pip install ankh`"),
        "transformers": (env["transformers"], "needs transformers"),
        "esm_sdk": (env["esm_sdk"], "needs EvolutionaryScale esm SDK (aux env)"),
        "saprot": (env["foldseek"] and env["transformers"] and pdbs(),
                   "needs foldseek + transformers + PDBs"),
        "proteinmpnn": (env["proteinmpnn_repo"] and pdbs(),
                        "needs tools/ProteinMPNN + PDBs"),
        "esm_if": (env["fair_esm"] and env["torch_scatter"] and pdbs(),
                   "needs fair-esm + torch_scatter + PDBs"),
        "prosst": (env["prosst_repo"] and env["transformers"] and pdbs(),
                   "needs tools/ProSST + transformers + PDBs"),
        "venus": (env["prosst_repo"] and env["transformers"] and pdbs() and msas(),
                  "needs tools/ProSST + PDBs + MSAs"),
        # SLAE builds mutant side chains with FASPR on the WT backbone, so it needs the
        # binary and a PDB per library -- and nothing else. It was reported as "unknown
        # requirement" purely because it had no entry here, which reads as an environment
        # failure when it is a gap in this checker.
        "slae": (env["faspr"] and pdbs(), "needs FASPR binary (MLDEX_FASPR) + PDBs"),
        "msa": (msas(), "needs MSAs"),
        "not_impl": (False, "encoder not implemented yet (registered stub)"),
        "na": (False, "not a per-variant embedding"),
        "unknown": (False, "unknown requirement"),
    }
    return checks[key]


def report(grid, datasets=None):
    """report.
    
    Notes:
        - scenarios that will actually run = runnable embeddings x runnable models x
          rest
    """
    from ..simulation.runner import build_grid
    env = environment()
    datasets = datasets or grid.get("datasets", [])
    embs = grid.get("embeddings", [])
    models = grid.get("models", [])
    print("=== mldex preflight ===")
    print(f"env: fair-esm={env['fair_esm']} torch_scatter={env['torch_scatter']} "
          f"esm_sdk={env['esm_sdk']} transformers={env['transformers']} ankh={env['ankh']} "
          f"foldseek={env['foldseek']} proteinmpnn_repo={env['proteinmpnn_repo']}")
    print(f"structures: pdb_dir={env['pdb_dir']} msa_dir={env['msa_dir']}")
    print(f"\nembeddings ({len(embs)}):")
    run_emb = []
    for e in sorted(embs):
        ok, why = _runnable(e, env, datasets)
        print(f"  [{'RUN ' if ok else 'SKIP'}] {e:28} {'' if ok else '- ' + why}")
        if ok:
            run_emb.append(e)
    print(f"\nregressors ({len(models)}):")
    run_mod = []
    for m in models:
        opt = m in ("xgboost", "lightgbm", "catboost")
        ok = (not opt) or env["regressors"].get(m, False)
        print(f"  [{'RUN ' if ok else 'SKIP'}] {m:16} {'' if ok else '- not installed'}")
        if ok:
            run_mod.append(m)
    runnable_grid = dict(grid, embeddings=run_emb, models=run_mod)
    total = len(build_grid(grid))
    live = len(build_grid(runnable_grid)) if run_emb and run_mod else 0
    print(f"\nscenarios: {live} runnable / {total} in grid "
          f"({total - live} will be skipped as error rows)")
    return {"runnable_embeddings": run_emb, "runnable_models": run_mod,
            "live_scenarios": live, "total_scenarios": total}


def main(argv=None) -> int:
    """Run the report standalone: `python -m mldex.hpc.preflight [--grid ...]`.

    Without this the module imports and exits silently, which is the worst possible
    behaviour for a preflight -- an operator reads no output as "nothing wrong" and spends
    an allocation. It exits non-zero when anything in the grid cannot run, so it also works
    as a gate in a submit script.
    """
    import argparse
    from pathlib import Path
    from .campaign import load_grid

    ap = argparse.ArgumentParser(description="report what will run in THIS environment")
    default_grid = Path(__file__).resolve().parents[3] / "config" / "campaign_mldex16.json"
    ap.add_argument("--grid", default=str(default_grid) if default_grid.exists() else None)
    args = ap.parse_args(argv)

    grid = load_grid(args.grid)
    res = report(grid)
    missing = (len(grid["embeddings"]) - len(res["runnable_embeddings"])
               + len(grid["models"]) - len(res["runnable_models"]))
    if missing:
        print(f"\nPREFLIGHT FAILED: {missing} factor level(s) cannot run here.")
        return 1
    print("\nPREFLIGHT OK: every representation and regressor in the grid is runnable.")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
