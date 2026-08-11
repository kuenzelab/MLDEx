# Top-level entry points for MLDEx.
# make test | covariates | select | analysis   (analysis needs an archived run log)
#
# Author: Raj
# License: MIT
PY      ?= python3
DATA    ?= $(CURDIR)/data/libraries
export MLDEX_DATA_DIR = $(DATA)
export PYTHONPATH = $(CURDIR)/src

.PHONY: help test covariates select landscape analysis clean
help:
	@echo "test        smoke tests, no cluster and no data required"
	@echo "covariates  landscape covariates for every library in config/libraries.yaml"
	@echo "select      the decorrelating library subset + achieved worst |rho|"
	@echo "landscape   covariates then select"
	@echo "analysis    the full regenerate-every-number pipeline (needs a run log)"

test:
	$(PY) -m pytest -q

covariates:
	$(PY) src/mldex/landscape/landscape_covariates.py \
	    --out tables/landscape_covariates.csv --endpoint percentile

select: covariates
	$(PY) src/mldex/landscape/select_libraries.py \
	    --covariate-table tables/landscape_covariates.csv \
	    --out tables/selected_libraries.csv -k 16 --min-per-assay 0

landscape: select

# The campaign analysis needs results/derived/*.parquet, which come from a run log. It is a
# separate target rather than the default because this repository ships no log -- see
# data/README.md. Four of its stages (05, 06, 12, 15) additionally write into a manuscript
# tree that is not part of this repository and will fail until one is present; they are
# carried for provenance and are not in the default chain.
analysis:
	$(MAKE) -C src/mldex/analysis tables figures

clean:
	rm -rf .pytest_cache **/__pycache__
