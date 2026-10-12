# 10 — Figures

**Figures are not part of the analysis.** Nothing in `scripts/` imports matplotlib and no
result depends on a plot, so a clone that only wants the numbers never runs any of this. The
figures are a manuscript artefact, built on their own:

```bash
bash tools/figures/build_figures.sh            # all 21 figures, PDF + 600 dpi PNG
bash tools/figures/build_figures.sh my_figs    # into a directory of your choosing
```

They read the derived CSVs that `scripts/05_analysis.sh` writes, so run that first. The
stage takes a couple of minutes.

## Where they land

`MLDEX_FIG_DIR` overrides everything. Otherwise figures go next to the manuscript when a
manuscript tree is present, and into `figures/` when it is not, so a clone that carries no
manuscript still builds every figure. `tools/figures/export_figures.py` then copies both formats into
one directory under the manuscript's own numbering — the generators name files after what
they show, which is more useful while working and useless when handing a set to a journal.

## Main text

| # | generator stem | what it shows |
|---|---|---|
| 1 | `fig1_design` | the factorial: libraries, their sizes and target counts, and what the initial draw already contains |
| 2 | `fig2_guidance` | what guidance buys, at matched **total** assays against random screening |
| 3 | `fig4_zeroshot` | a label-free zero-shot ranking as a comparator at equal total budget |
| 4 | `fig2_transfer` | the ranking of configurations is a property of the landscape |
| 5 | `fig3_selection` | four selection rules, and how well each one's pick transfers |
| 6 | `fig3_budget` | batch-size and initial-set rules against the assay budget |
| 7 | `fig6b_patience` | the batch-size crossover with the plateau rule removed |
| 8 | `fig4_plm` | when language-model features help, and when they do not |
| 9 | `fig7_family` | representation family against regressor |
| 10 | `fig5_default` | the cost–success frontier, with feature generation charged |
| 11 | `fig6_guide` | the configuration guide, ESM-C included |

## Supporting information

| # | generator stem | what it shows |
|---|---|---|
| S1 | `figS3_start_contamination` | how often the initial draw already holds a target |
| S2 | `figS4_heterogeneity` | I² per factor, across libraries |
| S3 | `figS5_factor_sd` | factor influence, per landscape |
| S4 | `figS2_budget_by_library` | budget curves, per landscape |
| S5 | `figS6_crossover` | the batch-size crossover budget, per landscape |
| S6 | `figS1_combo_by_library` | the leading combinations, per landscape |
| S7–S9 | `figS7/8/9_all_combos_A100/200/400` | all 28 representations × 8 regressors × 16 landscapes, at each budget |
| S10 | `figS10_group_transfer` | the transfer gap under protein- and study-level grouping |

S7–S9 come from `E6_all_combos_by_library.csv`, the 10,752-cell table written by
`tools/mldex_full_matrix_table.py` in the analysis. The figure that draws it used to compute
it too, which made a derived result reachable only by running matplotlib; tabulating and
drawing are now separate.

## House style

`tools/figures/style.py` holds the whole visual system: Okabe–Ito palettes, per-family
colours and markers, the type scale, panel letters, and the PDF + 600 dpi PNG export. Import
it rather than setting rcParams in a figure script.

Two conventions, both deliberate:

- **No titles inside the artwork.** Everything a reader needs is in the caption. A title
  baked into a figure duplicates the caption, drifts from it, and wastes vertical space in a
  two-column layout.
- **No footnotes inside the artwork** either, for the same reason.

## Rebuilding one figure

```bash
python tools/figures/mldex_final_figures.py fig_selection fig4
```

The function names are the generator stems minus the descriptive suffix (`fig_selection` →
`fig3_selection.pdf`). Each figure seeds its own RNG from its own name, so rebuilding one
gives exactly what rebuilding all of them would.

## Tables in the paper

Tables are not built here. Table 1 is generated from `T0_libraries.csv` and the supplementary
tables from the derived CSVs, all of which come out of
[08 — Analysis](08-analysis.md). No table in the paper is typed by hand, for the same reason
no number is.
