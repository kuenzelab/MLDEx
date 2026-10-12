# MLDEx - Per-library ESM-C read-out layer selection
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Per-library ESM-C read-out layer selection.

ESM-C exposes every hidden layer and the conventional final-layer read-out is not the best
one for fitness prediction; the published corpus found the useful layer varies by library
(GFP 2, PHOT 28, RASK 0, YAP1 7 out of 36). Picking it needs a sweep, and the sweep needs
three properties or it contaminates the campaign it feeds:

**Scored on held-out Spearman, never on campaign success.** Selecting a layer by the outcome
the campaign measures would make ESM-C's success rate partly a selection artefact. Rank
correlation on held-out variants is a different quantity and is measured before any campaign
starts.

**One layer per library, fixed before the run.** Choosing per (library, regressor, n_start)
cell -- as an earlier version of this did -- creates a different representation in each
cell and the factor stops being one level of the design.

**Declared as an asymmetry, not hidden.** Every other language model enters the design with
its conventional read-out and no search. ESM-C entering with a tuned one makes any
comparison involving it a tuned-versus-untuned contrast, which is why
preregistration.md 3.4 excludes ESM-C from the separability claim. This script does not
change that; it makes the tuning explicit and reproducible.

RUN THIS IN THE ESM-C ENVIRONMENT (envs/esmc), on a GPU node. It writes
config/esmc_layers.json, which the encoder then reads to emit one matrix per library.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))


def _spearman(a, b) -> float:
    from scipy.stats import spearmanr
    r = spearmanr(a, b).correlation
    return float(r) if np.isfinite(r) else -1.0


def sweep_library(name: str, layers: list[int], n_probe: int, seed: int,
                  model: str = "esmc_600m") -> dict:
    """Score every layer on one library by held-out Spearman of a ridge probe.

    A ridge probe, not the campaign's regressor zoo: the question is which layer carries
    fitness-relevant signal, and a linear read-out answers that without letting a
    particular regressor's inductive bias choose the representation.
    """
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    from mldex.simulation.data import load_dataset
    from mldex.simulation.extras import _esm_c_residues

    df = load_dataset(name)
    # load_dataset returns ['mutant', 'seq', 'Norm_Score_1', 'ddg']; there is no 'y'
    # column, which is what this asked for until it failed on the first library.
    ycol = "Norm_Score_1" if "Norm_Score_1" in df.columns else "y"
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(df), min(n_probe, len(df)), replace=False)
    seqs = [df["seq"].iloc[i] for i in idx]
    y = df[ycol].to_numpy(float)[idx]

    out = {}
    for L in layers:
        # The encoder resolves its layer from the environment (MLDEX_ESMC_LAYER wins
        # over the per-library map), so the sweep sets it per iteration rather than
        # threading a parameter the encoder does not accept.
        os.environ["MLDEX_ESMC_LAYER"] = str(L)
        os.environ["MLDEX_ESMC_LAYER"] = str(L)
        # _esm_c_residues returns a GENERATOR yielding one (L_i, d) array per sequence,
        # with L_i varying by sequence -- so it neither stacks into an array directly nor
        # mean-pools along an axis. Pool each sequence's residues, then stack to (n, d).
        X = np.asarray([np.asarray(r, dtype=np.float32).mean(axis=0)
                        for r in _esm_c_residues(model)(seqs)], dtype=np.float32)
        scores = []
        for tr, va in KFold(n_splits=3, shuffle=True, random_state=seed).split(X):
            m = Ridge(alpha=1.0).fit(X[tr], y[tr])
            scores.append(_spearman(y[va], m.predict(X[va])))
        out[L] = float(np.mean(scores))
        print(f"    layer {L:3d}  held-out rho = {out[L]:+.4f}", flush=True)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--libraries", nargs="*")
    ap.add_argument("--model", default="esmc_600m")
    ap.add_argument("--layers", nargs="*", type=int,
                    help="default: every layer the model exposes")
    ap.add_argument("--n-probe", type=int, default=2000,
                    help="variants sampled per library; the sweep is a probe, not a campaign")
    ap.add_argument("--seed", type=int, default=20260812)
    ap.add_argument("--out", default=str(ROOT / "config" / "esmc_layers.json"))
    args = ap.parse_args(argv)

    import yaml
    libs = yaml.safe_load((ROOT / "config" / "libraries.yaml").read_text())
    names = args.libraries or [e["name"] for e in libs["libraries"]]

    # ESMC_LAYERS in extras.py is the per-library CHOSEN layer from the published corpus,
    # not a layer count -- reading it as a count is a mistake this script made once.
    N_LAYERS = {"esmc_600m": 36, "esmc_300m": 30}
    layers = args.layers or list(range(N_LAYERS.get(args.model, 0)))
    if not layers:
        raise SystemExit(f"unknown layer count for {args.model}; pass --layers explicitly")

    out_path = Path(args.out)
    chosen = json.loads(out_path.read_text()) if out_path.exists() else {}
    print(f"ESM-C layer sweep: {len(names)} libraries x {len(layers)} layers, "
          f"{args.n_probe} probe variants, scored by held-out Spearman\n")

    for name in names:
        if name in chosen:
            print(f"  {name}: layer {chosen[name]['layer']} already chosen; skipping")
            continue
        print(f"  {name}:", flush=True)
        try:
            scores = sweep_library(name, layers, args.n_probe, args.seed, args.model)
        except Exception as e:
            print(f"    FAILED: {type(e).__name__}: {e}", flush=True)
            continue
        best = max(scores, key=scores.get)
        chosen[name] = {"layer": int(best), "heldout_spearman": scores[best],
                        "model": args.model, "n_probe": args.n_probe,
                        "all_layers": {str(k): v for k, v in scores.items()}}
        print(f"    -> layer {best} (rho = {scores[best]:+.4f})", flush=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(chosen, indent=2, sort_keys=True) + "\n")

    print(f"\nwrote {out_path}  ({len(chosen)}/{len(names)} libraries)")
    if len(chosen) < len(names):
        print("INCOMPLETE: rerun to finish the remaining libraries (results are resumed).")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
