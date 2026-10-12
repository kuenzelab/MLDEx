# The research idea, and the story across three studies

> **Historical working note.** Kept for provenance, not maintained. It records what was
> happening at the time it was written, including plans that changed, paths that no longer
> exist and counts that were later corrected. For the current state read
> [the documentation index](../README.md); for what changed and why, read
> [the changelog](../changelog.md).
>
> MLDEx is **one project and one paper**. Earlier stages described here — a smaller thesis
> analysis and a four-landscape manuscript — are superseded stages of the same study, not
> separate work, and are not cited as prior work anywhere.

Author: Raj · Last updated: 2026-08-24

This is the intellectual narrative — what question this work actually answers, why it's
worth a *Briefings in Bioinformatics* or *JCIM* paper, and how the three studies that make
up this project (small thesis → MLDEx-145k → MLDEx) fit together as one argument.
`PROJECT_STATUS.md` covers the operational side (what's running, what it costs); this
covers the idea.

## The question

Machine-learning-guided directed evolution (MLDE) asks a model to pick which protein
variants to test next, to reach a high-activity variant in as few experimental rounds as
possible. Doing that requires four choices: **which sequence/structure representation**,
**which regressor**, **which rule** picks the next batch, and **how big** that batch is.

The field routinely compares these choices — "ESM embeddings beat one-hot," "random forest
beats a neural net," "expected improvement beats greedy" — but almost always by tuning the
modelling choices (representation, regressor) and the experimental choices (acquisition
rule, batch size) **separately**, on a handful of libraries, and reporting whichever method
won the most head-to-head comparisons. That leaves an open question this project actually
answers: **when you cross all four choices together, properly, at scale — does "best
configuration" mean anything stable, or does it depend on which library you happen to be
looking at and how you chose to summarise the result?**

## The arc: three studies, increasing rigor and scale

### Study 1 — the original thesis (small, exploratory)

2,360 runs. 42 combinations (7 representations × 6 regressors). Greedy acquisition only, one
batch size. This surfaced an apparent headline result — a particular representation +
regressor combination (ProstT5 embeddings with random forest) looked like the strongest,
most consistent choice, and a related claim held that only that combination could reliably
solve the hardest of the four libraries (PHOT, a phototropin/LOV domain).

Both claims were reported the way this kind of study is usually reported: **by counting how
often each combination "won"** a head-to-head comparison across scenarios.

### Study 2 — MLDEx-145k, the confirmatory re-execution (the BiB paper)

The thesis's own limitations section promised a confirmatory re-run under a corrected,
ranking-complete pipeline. That promise is what became this study: **145,000 runs**, the
same four libraries, but the design widened substantially — 24 representations × 9
regressors × 3 acquisition policies × 3 seeds — and, critically, the *statistics* changed:
proper interval estimation, multiplicity-corrected pairwise tests (exact McNemar + Holm),
and heterogeneity testing across libraries (I²) instead of raw win-counts.

**This is where the paper's real finding emerged, and it's not "here is the best method."**
Re-examined properly, the Study 1 claims mostly did not survive:

- **Win-counting was itself the confound.** Every library contributes the same fractional
  win-credit in total, but on easy libraries that credit splits ~200 ways while on the one
  hard library it concentrates on a few specialists. The pooled "winner" ranking was, in
  effect, a ranking of who's best at the one hard library — not a general winner.
- **Pooled, almost nothing is statistically separable.** Zero of 215 competitors beat the
  presumed winner after multiplicity correction; a cheap physicochemical descriptor with
  plain ridge regression was statistically indistinguishable from the expensive PLM-based
  leader, at a fraction of the compute cost.
- **The "most robust" claim survives, but only under the right definition.** Ranked by
  worst-case performance across libraries (maximin — what "robust to an unknown landscape"
  actually means), the original leading combination *does* come out on top, and reliably so
  under bootstrap resampling. Ranked by naive win-count, it does not clearly lead. Same data,
  different summary statistic, different answer.
- **"Only this combination solves the hard library" was false** — cheaper specialists solve
  it too, they just fail everywhere else, which is exactly why they lose on the robustness
  criterion even as they win on that one library.

That reframing is the paper's actual title and thesis: *"In machine-learning-guided directed
evolution, which configuration choice matters depends on the library, and how much it
matters depends on the reporting convention."* The contribution isn't a recommended method —
it's a demonstration that three of the four configuration effects change magnitude
substantially (in one case, several-fold) purely as a function of *how you choose to
summarise the result* (rescoring convention, summary statistic, reported scale), while only
the *sign* and within-convention ordering are actually set by the method. The paper delivers
six reporting conventions as the transferable, reusable output, rather than a single "use
this configuration" verdict — because the study's own evidence is that such a verdict
wouldn't transfer.

This is the manuscript currently under **major revision at Briefings in Bioinformatics**;
the reviewer checklist (reframing claims to match evidence, statistical rigor, data
integrity, missing control arms, presentation) has been substantially addressed.

### Study 3 — MLDEx, the pre-registered stress test (in progress)

Study 2 answered its question on **four** libraries. A natural and important follow-up
question — the one a careful reviewer or a replication-minded reader would ask next — is
whether the *central finding* (that configuration effects are library-dependent and
reporting-convention-dependent) itself generalizes, or whether it's an artifact of having
only four libraries to look at.

**MLDEx is that test, pre-registered before any run.** 16 libraries (up from 4) —
substitution and combinatorial, spanning binding, catalytic activity, organismal fitness,
and stability, from 2,638 to 536,962 variants — crossed against 28 representations, 9
regressors, 4 initial-set sizes, 4 batch sizes, 3 acquisition policies, and 3 seeds:
**580,608 campaigns**, the largest of the three studies by a wide margin.

Its primary, pre-registered hypothesis (**H1**) is a direct scale-up of Study 2's core
claim: that the *ranking* of which configuration choice matters most is not constant across
libraries — tested formally via cross-library heterogeneity (Cochran's Q, I² with
cluster-robust intervals) rather than asserted from four data points. A secondary hypothesis
(**H2**) rules out the simplest alternative explanation (that apparent library-dependence is
just target density in disguise). A tertiary, explicitly non-gating pilot (**H3**) asks
whether a pre-computed epistasis measure predicts which decision dominates on a library —
scoped only to the 11 combinatorial libraries where that measure is meaningful, and reported
as null rather than defaulted if it doesn't pan out.

MLDEx also closes several concrete gaps Study 2's own limitations left open: no
stability prefilter this time (both the filtered and unfiltered ΔΔG regimes are testable);
ESM-C now gets a genuine per-library best-layer selection instead of reusing four
thesis-era numbers; SLAE structural embeddings are actually swept, not just encoded and set
aside; and initial-set-size coverage is complete rather than partially dropped.

**Status:** 373,277 of 580,608 campaigns completed (64.3%) before compute cost (see
`PROJECT_STATUS.md`) forced a pause; the completed subset is a large, valid, pre-registered
partial dataset, and whether it already suffices to test H1/H2 with adequate power, or the
remainder needs to be finished on the Leipzig cluster, is the next real decision.

## Why this is a paper, not just a benchmark table

The reason this fits *Briefings in Bioinformatics* or *JCIM* rather than being "one more
MLDE leaderboard" is the meta-scientific claim itself: **method comparisons in this field
are more sensitive to reporting convention than to the method being compared**, and that
claim is now being tested for whether it survives a 4x increase in library diversity and a
4x increase in run count. A result either way is publishable: if H1 replicates at 16
libraries, it upgrades from "observed in four libraries" to "a structural property of MLDE
benchmarking"; if it doesn't, that is itself an important, reportable boundary condition.

## What ties the three studies together for the manuscript

1. **Motivation** (Study 1): a plausible, standard-practice benchmark produces a clean
   "winner."
2. **The twist** (Study 2, the core paper): properly re-executed and analysed, that winner
   dissolves into a convention-dependent artifact — except for one claim (robustness under
   maximin), which survives and sharpens.
3. **The stress test** (Study 3, MLDEx): does the *twist itself* — library-dependent,
   convention-dependent configuration effects — hold up when the corpus quadruples in size
   and diversity? This is what turns a single-paper finding into a durable methodological
   result other benchmarkers can rely on.

## Where the supporting material lives

- Manuscript source: `MAP/manuscript/shared/` (`title.tex`, `abstract.tex`, `body.tex`,
  `corpus.tex`, `si_body.tex`) — the Study 2 / MLDEx-145k paper, mid-revision at BiB.
- Formal hypotheses and design commitments for Study 3: `mldex/preregistration.md`.
- What Study 3 confirms, contradicts, or cannot yet test relative to Study 2's claims:
  tracked in project memory (`fastbench-vs-manuscript-deltas`) — worth reading before
  drafting any Study 3 results section, since several Study 2 claims already did **not**
  reproduce cleanly even at 145k-run scale (e.g. "ProteinMPNN probabilities consistently
  detrimental" did not hold; best regressor shifted from RF to XGBoost once XGBoost was
  added to the grid) and Study 3's results need to be read against that record, not treated
  as a first look.
- Operational state of Study 3's compute campaign: `mldex/PROJECT_STATUS.md`.
