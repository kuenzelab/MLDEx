#!/usr/bin/env bash
# MLDEx - Every analysis result, from the reduced run log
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
RUNS="${MLDEX_RUNS:-$ROOT/results/derived/mldex_runs.parquet}"
FINAL="${MLDEX_FINAL:-$ROOT/results/derived/final}"
COV="${MLDEX_COVARIATES:-$ROOT/tables/landscape_covariates.csv}"
PATIENCE="${MLDEX_PATIENCE:-$ROOT/results/analysis_input/patience}"

# Two of these tools also emit LaTeX macros for the manuscript as a side effect. That is not
# an analysis result, so by default it lands in results/ and is ignored; point MLDEX_TEX at a
# manuscript tree to send it there instead. See tools/manuscript/build_numbers.sh.
TEX="${MLDEX_TEX:-$ROOT/results/derived/numbers_tex}"
mkdir -p "$TEX" "$FINAL"

export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
cd "$ROOT"
[[ -f "$RUNS" ]] || { echo "[analysis] $RUNS missing -- run scripts/04_reduce.sh" >&2; exit 1; }

if [[ ! -f "$COV" ]]; then
    echo "[analysis] landscape covariates missing; computing them"
    MLDEX_DATA_DIR="${MLDEX_DATA_DIR:-$ROOT/data/libraries}" \
    python src/mldex/landscape/landscape_covariates.py --out "$COV" --endpoint percentile
fi

echo "[analysis] 1/9 headline tables, factor ordering, transfer gap, contrasts"
python tools/mldex_final_tables.py --runs "$RUNS" --covariates "$COV" --out "$FINAL"

echo "[analysis] 2/9 per-library detail"
python tools/mldex_extra_tables.py --runs "$RUNS" --out "$FINAL"

echo "[analysis] 3/9 what guidance buys, and which selection rule transfers"
python tools/mldex_positive_results.py --runs "$RUNS" --out "$FINAL"

# ESM-C is a level of the design but is excluded from the separability claim: its read-out
# layer was chosen on held-out data while every other language model enters with its
# conventional read-out. The guide is therefore built over 27 x 8 = 216 combinations.
# --include-esmc gives 224 and answers a different question; Figure 11's ESM-C row comes
# from E4_recommendations_with_esmc.csv in stage 2, which is built for that purpose.
echo "[analysis] 4/9 configuration guide, at both assay budgets"
for A in 100 400; do
    python tools/mldex_config_guide.py --runs "$RUNS" --covariates "$COV" \
        --out "$FINAL/config_A$A" --endpoint "prim_at_$A"
done

echo "[analysis] 5/9 grouping sensitivity of the transfer gap"
python tools/mldex_group_transfer.py --runs "$RUNS" --out "$FINAL"

echo "[analysis] 6/9 every representation x regressor x landscape cell"
python tools/mldex_full_matrix_table.py --runs "$RUNS" --out "$FINAL"

if [[ -d "$PATIENCE" ]]; then
    echo "[analysis] 7/9 patience-free arm"
    python tools/mldex_patience.py --patience "$PATIENCE" --runs "$RUNS" \
        --out "$FINAL" --tex "$TEX"
else
    echo "[analysis] 7/9 patience-free arm SKIPPED -- $PATIENCE not present"
fi

# The zero-shot comparator scores variants from a cached language-model matrix, so unlike
# everything else here it needs the feature cache and not only the run log. Where the cache
# is absent the published zeroshot.csv is used if present, and the comparator is skipped
# otherwise -- the three R2 tables and Figure 3 then do not build.
if [[ -n "${MLDEX_RESCORE_ZEROSHOT:-}" ]]; then
    echo "[analysis] 8/9 zero-shot comparator (re-scoring from the feature cache)"
    python tools/mldex_zeroshot_baseline.py --out "$FINAL/zeroshot.csv"
elif [[ -f "$FINAL/zeroshot.csv" ]]; then
    echo "[analysis] 8/9 zero-shot comparator: using the archived $FINAL/zeroshot.csv"
else
    echo "[analysis] 8/9 zero-shot comparator SKIPPED -- no zeroshot.csv and no feature cache"
fi

echo "[analysis] 9/9 revision quantities, then the independent audit"
python tools/mldex_revision_numbers.py --runs "$RUNS" --final "$FINAL" --out "$TEX"
python tools/mldex_audit.py --runs "$RUNS" --out "$FINAL"

echo "[analysis] done -> $FINAL"
