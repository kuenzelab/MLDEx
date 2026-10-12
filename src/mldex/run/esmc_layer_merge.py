# MLDEx - Merge per-library ESM-C layer choices written by the sweep array
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Merge per-library ESM-C layer choices written by the sweep array.

The sweep runs one library per array task so sixteen GPUs work at once; each task
writes its own sidecar because sixteen tasks rewriting one shared JSON is a
lost-update race. This folds them back into the file `extras._swept_layers` reads.

Reports which libraries the sweep moved off the published-corpus layer, because that
is the part a reader of the results will want to see stated rather than inferred.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default=str(ROOT / "config" / "esmc_layers.d"))
    ap.add_argument("--out", default=str(ROOT / "config" / "esmc_layers.json"))
    ap.add_argument("--expect", type=int, default=16,
                    help="libraries expected; a short merge exits non-zero")
    args = ap.parse_args(argv)

    src, out = Path(args.dir), Path(args.out)
    if not src.is_dir():
        print(f"no sidecar directory {src} -- has the sweep run?", file=sys.stderr)
        return 1

    merged: dict = {}
    for f in sorted(src.glob("*.json")):
        try:
            merged.update(json.loads(f.read_text()))
        except Exception as e:
            print(f"  SKIP {f.name}: {type(e).__name__}: {e}", file=sys.stderr)

    if not merged:
        print(f"no usable sidecars in {src}", file=sys.stderr)
        return 1

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n")

    # The published-corpus layers, for a difference report.
    sys.path.insert(0, str(ROOT / "src"))
    try:
        from mldex.simulation.extras import ESMC_LAYERS as PUBLISHED
    except Exception:
        PUBLISHED = {}

    print(f"merged {len(merged)} libraries -> {out}\n")
    for lib in sorted(merged):
        rec = merged[lib]
        rho = rec.get("heldout_spearman")
        old = PUBLISHED.get(lib)
        note = ""
        if old is not None and old != rec["layer"]:
            note = f"   (published corpus used {old} -- CHANGED)"
        elif old is not None:
            note = "   (matches published corpus)"
        r = f"{rho:+.4f}" if isinstance(rho, (int, float)) else "?"
        print(f"  {lib:9s} layer {rec['layer']:3d}   held-out rho {r}{note}")

    missing = args.expect - len(merged)
    if missing > 0:
        print(f"\nINCOMPLETE: {missing} libraries have no sidecar. Re-run the sweep array;"
              f"\nit resumes, so finished libraries are not recomputed.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
