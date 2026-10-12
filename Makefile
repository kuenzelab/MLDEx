# MLDEx - Top-level entry points: one target per script in scripts/
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

SHELL   := /bin/bash
PY      ?= python3
ROOT    := $(CURDIR)
export PYTHONPATH = $(ROOT)/src
export MLDEX_DATA_DIR ?= $(ROOT)/data/libraries

.PHONY: help install data demo campaign reduce analysis reproduce \
        landscape archive test lint clean

help:
	@echo "install     conda environment, editable install, smoke tests"
	@echo "data        download and verify ProteinGym 1.3, prepare the 16 libraries"
	@echo "demo        eight campaigns on one library, end to end"
	@echo "campaign    run a campaign grid (asks first; this is the expensive one)"
	@echo "reduce      cycle logs -> one row per campaign"
	@echo "analysis    -> every analysis result in results/derived/final"
	@echo "reproduce   reduce, then analysis"
	@echo "landscape   landscape covariates and the decorrelating library subset"
	@echo "archive     assemble the Zenodo deposit"
	@echo "test        smoke tests; no cluster, no data"
	@echo "lint        every script carries the canonical header"
	@echo ""
	@echo "Figures are not part of this chain and are not needed for any result."
	@echo "They are a manuscript artefact: bash tools/figures/build_figures.sh"

install:   ; bash scripts/00_install.sh
data:      ; bash scripts/01_get_data.sh
demo:      ; bash scripts/02_demo.sh
campaign:  ; bash scripts/03_run_campaign.sh
reduce:    ; bash scripts/04_reduce.sh
analysis:  ; bash scripts/05_analysis.sh
archive:   ; bash scripts/06_build_archive.sh

reproduce: reduce analysis

# The library selection gate: covariates for all 16 libraries, then the subset that
# decorrelates them. Runs today on the pinned ProteinGym tables; needs no run log.
landscape:
	$(PY) src/mldex/landscape/landscape_covariates.py \
	    --out tables/landscape_covariates.csv --endpoint percentile
	$(PY) src/mldex/landscape/select_libraries.py \
	    --covariate-table tables/landscape_covariates.csv \
	    --out tables/selected_libraries.csv -k 16 --min-per-assay 0

test:
	$(PY) -m pytest -q

lint:
	$(PY) tools/stamp_headers.py --check

clean:
	rm -rf .pytest_cache **/__pycache__
