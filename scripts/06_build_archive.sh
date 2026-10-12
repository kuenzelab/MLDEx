#!/usr/bin/env bash
# MLDEx - Assemble the Zenodo deposit into one checksummed, ready-to-upload directory
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$ROOT/../mldex_zenodo}"
VERSION="${MLDEX_VERSION:-1.0.0}"

export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
cd "$ROOT"

# The code snapshot is taken from git, not from the working copy, so the deposit records a
# commit rather than whatever happened to be on disk. Uncommitted work would be invisible in
# the deposit while still being visible here, which is the one way this can mislead.
if ! git diff --quiet || ! git diff --cached --quiet; then
    echo "[archive] WARNING: uncommitted changes. The deposit will carry HEAD, not your" >&2
    echo "[archive]          working copy. Commit first unless that is what you want." >&2
    if [[ "${MLDEX_YES:-0}" != "1" ]]; then
        read -r -p "[archive] continue? [y/N] " reply
        [[ "$reply" == [yY]* ]] || exit 1
    fi
fi

python tools/build_zenodo_archive.py --out "$OUT" --version "$VERSION" "${@:2}"

cat <<MSG

[archive] Next:
  1. check MANIFEST.csv and the total size
  2. create the Zenodo deposit, upload, and reserve the DOI
  3. put the reserved DOI into CITATION.cff, docs/13-zenodo-archive.md and the manuscript,
     then rebuild the deposit so the code it carries quotes its own DOI
MSG
