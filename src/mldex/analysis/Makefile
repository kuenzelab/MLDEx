# Reproduce the entire Briefings in Bioinformatics submission package from the raw
# campaign log. Run from the repository root:  make -C analysis all
#
#   make -C analysis data      parquet views + QC report
#   make -C analysis gates     the nine QC gates + the SI analyses
#   make -C analysis spans     the slow GEE re-fits and rank bootstrap (skipped when current)
#   make -C analysis tables    every CSV in results/tables + results/numbers.json
#   make -C analysis figures   main-text and supplementary figures
#   make -C analysis previews  fast low-resolution figure previews
#   make -C analysis paper     paper/main.pdf and supplementary/supplementary.pdf
#   make -C analysis docx      paper/main.docx and supplementary/supplementary.docx
#   make -C analysis check     submission checks (refs, fonts, overfull boxes)
#   make -C analysis all       everything above

PY      := python3
ROOT    := $(CURDIR)/..
DERIVED := $(ROOT)/results/derived
TABLES  := $(ROOT)/results/tables
PAPER   := $(ROOT)/manuscript/paper
PRE  := $(ROOT)/manuscript/preprint
SUPP    := $(ROOT)/manuscript/supplementary
MASTER  := $(ROOT)/src/mldex/results/mldex_master.csv

RUNS    := $(DERIVED)/runs.parquet
CYCLES  := $(DERIVED)/cycles.parquet
NUMBERS := $(ROOT)/results/numbers.json

.PHONY: all data gates spans tables figures previews paper docx check clean distclean
.DELETE_ON_ERROR:

all: check

# ---- stage 0: load and QC ------------------------------------------------------------
data: $(RUNS)
# One recipe writes both parquet views. Listing them as co-targets makes make run the
# stage once per target, so the second is derived from the first instead.
$(RUNS): 00_load_and_qc.py style.py $(MASTER)
	$(PY) 00_load_and_qc.py
$(CYCLES): $(RUNS)
	@test -f $@ || $(PY) 00_load_and_qc.py

# ---- stages 1-2: tables --------------------------------------------------------------
DESCRIPTIVES := $(TABLES)/success_marginals.csv
STATISTICS   := $(TABLES)/glmm_coefficients.csv

$(DESCRIPTIVES): 01_descriptives.py style.py $(RUNS) $(CYCLES)
	$(PY) 01_descriptives.py

$(STATISTICS): 02_statistics.py style.py $(RUNS)
	$(PY) 02_statistics.py

# Everything else that calls style.write_numbers(). These must all run before
# 12_inject_numbers.py: the injector snapshots numbers.json into the three numbers.tex
# files, and 06_check_submission.py fails any .tex older than the .json it came from.
# Running one of these by hand after a build is exactly what trips that check.
# The two span re-fits are file targets rather than phony recipe steps. Each fits the
# headline GEE five to eight times over the whole block and costs minutes, and neither
# depends on anything the fast gates produce -- only on the run log and on 11_stratified.py,
# from which both import the estimator. Declaring their outputs lets make skip them when
# they are current, while a clean tree still builds them because `gates` depends on the
# files. Keeping them inside the phony recipe re-fitted every model on every `make check`.
SPANOUT := $(TABLES)/spans_by_outcome.csv
RISKDIFF := $(TABLES)/spans_risk_difference.csv
RANKS := $(TABLES)/rank_probabilities.csv
SPANSD := $(TABLES)/span_vs_between_level_sd.csv
SMALLG := $(TABLES)/smallG_interval_sensitivity.csv
FAMILY := $(TABLES)/resolution_by_family.csv
ENDPOINT := $(TABLES)/endpoint_sensitivity.csv
EXTENSION := $(TABLES)/extension_representation_ranking.csv
XOVER := $(TABLES)/batch_crossover_curve.csv
CRTWO := $(TABLES)/heterogeneity_cr2.csv
SHRINK := $(TABLES)/shrinkage_bias_contrast.csv
CENS := $(TABLES)/censoring_crossover_points.csv

$(SPANOUT): 22_matched_budget_spans.py 11_stratified.py style.py $(RUNS) $(CYCLES)
	$(PY) 22_matched_budget_spans.py

$(RISKDIFF): 23_interaction_and_scale.py 22_matched_budget_spans.py 11_stratified.py \
             style.py $(RUNS) $(CYCLES)
	$(PY) 23_interaction_and_scale.py

$(RANKS): 24_rank_vectors.py style.py $(RUNS)
	$(PY) 24_rank_vectors.py

$(SPANSD): 25_span_scale_and_clustering.py 11_stratified.py style.py $(RUNS)
	$(PY) 25_span_scale_and_clustering.py

$(SMALLG): 26_smallG_corrections.py 25_span_scale_and_clustering.py 11_stratified.py \
           style.py $(RUNS)
	$(PY) 26_smallG_corrections.py

$(FAMILY): 27_family_bounds.py style.py $(RUNS) $(SMALLG)
	$(PY) 27_family_bounds.py

$(ENDPOINT): 28_threshold_and_budget.py style.py $(RUNS) $(CYCLES)
	$(PY) 28_threshold_and_budget.py

$(EXTENSION): 30_extension_arms.py style.py $(RUNS)
	$(PY) 30_extension_arms.py

$(XOVER): 31_batch_crossover.py style.py $(RUNS) $(CYCLES)
	$(PY) 31_batch_crossover.py

$(CRTWO): 32_cr2_heterogeneity.py 11_stratified.py 22_matched_budget_spans.py \
          23_interaction_and_scale.py style.py $(RUNS) $(CYCLES)
	$(PY) 32_cr2_heterogeneity.py

$(SHRINK): 33_shrinkage_bias.py 11_stratified.py 23_interaction_and_scale.py \
           02_statistics.py style.py $(RUNS)
	$(PY) 33_shrinkage_bias.py

$(CENS): 34_censoring_contrasts.py style.py $(RUNS) $(CYCLES)
	$(PY) 34_censoring_contrasts.py

gates: $(DESCRIPTIVES) $(STATISTICS) $(SPANOUT) $(RISKDIFF) $(RANKS) $(SPANSD) $(SMALLG) \
       $(FAMILY) $(ENDPOINT) $(EXTENSION) $(XOVER) $(CRTWO) $(SHRINK) $(CENS)
	$(PY) 08_gates.py
	$(PY) 09_gate1_reanalysis.py
	$(PY) 10_gates45.py
	$(PY) 11_stratified.py
	$(PY) 14_si_analyses.py
	$(PY) 19_ddg_coverage.py
	$(PY) 20_starting_set_audit.py
	$(PY) 21_assay_accounting.py

spans: $(SPANOUT) $(RISKDIFF) $(RANKS) $(SPANSD) $(SMALLG)

tables: gates ## every number in the manuscript
$(NUMBERS): tables

# ---- stage 3: figures ----------------------------------------------------------------
# 13_figures_v3.py also writes numbers.json, so it belongs upstream of the injector too.
figures: tables
	$(PY) 03_figures_main.py
	$(PY) 04_figures_si.py
	$(PY) 13_figures_v3.py
	$(PY) 16_esmc_legacy.py
	$(PY) 17_esmc_layers.py

previews: paper
	$(PY) $(CURDIR)/18_previews.py

# ---- stage 4: documents --------------------------------------------------------------
paper: figures
	$(PY) $(CURDIR)/12_inject_numbers.py
	$(PY) $(CURDIR)/15_si_table_fragments.py
	cd $(PAPER) && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
	cd $(PRE)   && latexmk -pdf -interaction=nonstopmode -halt-on-error preprint.tex
	@# same source, SI switch: one .tex -> two PDFs
	cd $(PRE)   && pdflatex -interaction=nonstopmode -jobname=preprint_SI \
	                 "\def\SIBUILD{}\input{preprint.tex}" >/dev/null
	cd $(PRE)   && pdflatex -interaction=nonstopmode -jobname=preprint_SI \
	                 "\def\SIBUILD{}\input{preprint.tex}" >/dev/null
	cd $(SUPP)  && latexmk -pdf -interaction=nonstopmode -halt-on-error supplementary.tex

docx: paper
	$(PY) $(CURDIR)/05_make_docx.py

check: docx
	$(PY) $(CURDIR)/06_check_submission.py

# ---- housekeeping --------------------------------------------------------------------
clean:
	cd $(PAPER) && latexmk -C >/dev/null 2>&1 || true
	cd $(PRE)   && latexmk -C >/dev/null 2>&1 || true
	cd $(SUPP)  && latexmk -C >/dev/null 2>&1 || true

distclean: clean
	rm -rf $(DERIVED) $(TABLES) $(NUMBERS) $(ROOT)/results/previews
	rm -f $(PAPER)/figures/*.pdf $(PAPER)/figures/*.png $(SUPP)/figures/*.pdf
