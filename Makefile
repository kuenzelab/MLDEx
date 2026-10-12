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

.PHONY: help install data demo campaign reduce tables figures numbers reproduce \
        landscape archive test lint clean

help:
	@echo "install     conda environment, editable install, smoke tests"
	@echo "data        download and verify ProteinGym 1.3, prepare the 16 libraries"
	@echo "demo        eight campaigns on one library, end to end"
	@echo "campaign    run a campaign grid (asks first; this is the expensive one)"
	@echo "reduce      cycle logs -> one row per campaign"
	@echo "tables      -> every derived table the paper reports"
	@echo "figures     -> every figure, PDF and 600 dpi PNG"
	@echo "numbers     -> the LaTeX macros the manuscript cites"
	@echo "reproduce   reduce, tables, figures"
	@echo "landscape   landscape covariates and the decorrelating library subset"
	@echo "archive     assemble the Zenodo deposit"
	@echo "test        smoke tests; no cluster, no data"
	@echo "lint        every script carries the canonical header"

install:   ; bash scripts/00_install.sh
data:      ; bash scripts/01_get_data.sh
demo:      ; bash scripts/02_demo.sh
campaign:  ; bash scripts/03_run_campaign.sh
reduce:    ; bash scripts/04_reduce.sh
tables:    ; bash scripts/05_tables.sh
figures:   ; bash scripts/06_figures.sh
numbers:   ; bash scripts/07_numbers.sh
archive:   ; bash scripts/08_build_archive.sh

reproduce: reduce tables figures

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
