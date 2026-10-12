#!/usr/bin/env bash
# MLDEx - Fetch the 16 ProteinGym libraries and their structures, and verify them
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

# MLDEX_DATA_DIR names the LIBRARIES directory everywhere else, so this script must not
# reuse it for the directory above: doing so would nest data/libraries/libraries under a
# configuration that works correctly for every other script.
DATA="${MLDEX_DATA_ROOT:-$ROOT/data}"
RAW="$DATA/raw"

# ProteinGym 1.3, the release the whole campaign was run against. Pinning the Zenodo record
# rather than the project's latest download link is deliberate: a later release renumbers
# assays, and the library set was chosen against the 1.3 catalogue.
REC=15293562
BASE="https://zenodo.org/api/records/$REC/files"

mkdir -p "$RAW" "$DATA/libraries" "$DATA/structures"
cd "$RAW"

fetch () {   # fetch <filename> <md5>
    local name="$1" md5="$2"
    if [[ -f "$name" ]] && echo "$md5  $name" | md5sum -c --status; then
        echo "[data] $name present and checksums"
        return
    fi
    echo "[data] downloading $name"
    curl -fL --retry 3 -o "$name" "$BASE/$name/content"
    echo "$md5  $name" | md5sum -c -
}

fetch DMS_ProteinGym_substitutions.zip ca1a4d46941ef33cc972245347118c7d
fetch DMS_substitutions.csv            c434631737013fceb56efc98056151e0
fetch ProteinGym_AF2_structures.zip    442881616899de02cd1c1b0a57badd37

echo "[data] extracting"
mkdir -p unz_dms unz_str
unzip -qnd unz_dms DMS_ProteinGym_substitutions.zip
unzip -qnd unz_str ProteinGym_AF2_structures.zip

echo "[data] selecting the 16 libraries named in config/libraries.yaml"
PYTHONPATH="$ROOT/src" python "$ROOT/tools/prepare_libraries.py" \
    --raw "$RAW" --out "$DATA"

echo "[data] done. Libraries in $DATA/libraries, structures in $DATA/structures."
echo "[data] Point MLDEX_DATA_DIR at $DATA/libraries when you run a campaign."
