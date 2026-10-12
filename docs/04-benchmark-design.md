# 04 — Benchmark design

![The benchmark in one picture: the 16 landscapes, the four crossed decisions, and the
five-step campaign loop that each configuration is run through.](mldex-workflow.png)

## The unit of analysis is a campaign, not a prediction

ProteinGym and FLIP score a model on held-out variants. MLDEx asks a different question:
starting from a small labelled set and a fixed experimental budget, **does a configuration
find a top variant?** The unit is a *campaign* — one simulated directed-evolution experiment
on one library with one configuration — and the outcome is whether it reached a target, not
how well it ranked a test set. A configuration can rank beautifully and still fail to find
anything, and the two are measured differently here on purpose.

## The factorial

Four decisions are crossed in one balanced block, so that the return on an experimental
decision is measured against the return on a modelling one inside a single study:

| factor | levels | what it is |
|---|---|---|
| representation | 28 | how a variant becomes a feature vector |
| regressor | 9 | what is fitted to those features |
| acquisition | 3 | `greedy`, `ei` (expected improvement), `random` |
| initial set `n_start` | 4 | 100, 200, 500, 1000 |
| batch size `n_gain` | 4 | 10, 20, 50, 100 |
| library | 16 | see [03 — Data](03-data.md) |
| seed | 3 | 42, 43, 44 |

The two **modelling** decisions are representation and regressor; the two **experimental**
decisions are batch size and initial-set size; acquisition sits between them. Separating them
this way is what lets the paper say which kind of decision is worth more.

### The 28 representations

| family | levels |
|---|---|
| one-hot | `one_hot` |
| substitution matrix | `blosum45` `blosum50` `blosum62` `blosum80` `blosum90` |
| physicochemical | `georgiev` `kidera` `physchem` |
| protein language model | `esm2_t33_650M` `prot_t5` `prost_t5` `ankh_base` `esmc_600m` |
| structure-based | `saprot_650m` `prosst` `venus_rem` `esm_if1` `proteinmpnn_probs` `slae` |
| site-restricted | `site:georgiev` `site:prot_t5` `site:esm2_t33_650M` `site:slae` |
| wild-type delta | `delta:georgiev` `delta:prot_t5` `delta:esm2_t33_650M` `delta:slae` |

`site:` keeps per-residue features only at mutated positions; `delta:` takes the difference
from wild type there. Both are cheap transforms of a base representation, and both are in the
design precisely because they are cheap.

`esmc_600m` is a level of the design but is **excluded from the separability claim**: its
read-out layer was selected on held-out data per library, while every other language model
enters with its conventional read-out. Comparing a tuned level against untuned ones would
answer a different question.

### The 9 regressors

`linear`, `ridge`, `elastic_net`, `svr`, `gaussian_process`, `rf`, `lightgbm`, `xgboost`,
`mlp`.

Hyperparameter search is **equalised**: each regressor gets `max(20, 10 × n_hyperparameters)`
Optuna trials, so a 6-hyperparameter model is not handicapped against a 0-hyperparameter one.
This matters more than it sounds — a fixed trial budget searches the large spaces less
thoroughly, which inflates the apparent spread between regressors, in exactly the direction
that manufactures a representation-versus-regressor contrast rather than obscuring it.

`gaussian_process` was dropped mid-campaign on cost and has uneven coverage. It is excluded
from every analysed population; 41,075 of its campaigns sit in the log and are not used.

## The campaign protocol

1. Draw `n_start` variants uniformly from the library as the initial labelled set.
2. Fit the regressor on the representation of those variants, with Optuna hyperparameter
   search every 5 cycles.
3. Score the unlabelled pool; the acquisition function picks `n_gain` of them.
4. Reveal their true scores, append to the labelled set.
5. Stop on **success**, on **plateau** (10 cycles with no improvement), or at **40 cycles**.

### Endpoints

| endpoint | definition |
|---|---|
| primary | a variant in the library's **top 0.1 percentile** is reached |
| secondary | a variant scoring **≥ 0.95 × library maximum** is reached |

Both are recorded; the primary is used throughout because the secondary's threshold sits at a
fixed fraction of the maximum, which makes it much easier on some libraries than others. The
primary is also reported **at matched budgets** — reached within 100, 200 or 400 acquired
assays — because an as-terminated comparison lets a campaign that spent 4,000 assays find a
top-0.1% variant by luck and call it success.

### Two exclusions, both pre-treatment

- **Gaussian process** campaigns, as above.
- Campaigns whose **initial set already held a target** before any model was fitted. The
  draw is uniform over the library, so at `n_start = 1000` a top-0.1% variant is already in
  hand about 63% of the time. The same draw is shared by every arm of a scenario, so
  excluding on it conditions on a pre-treatment variable rather than on an outcome.

That leaves the populations the paper uses:

| population | campaigns |
|---|---|
| in the log | 557,143 |
| non-Gaussian-process | 516,068 |
| ... and no target in the initial set | 365,563 |
| ... and guided (greedy or EI) | 243,708 |

## Determinism

A campaign is a function of `(config, seed)`. `global_seed` in `config/factors.yaml` fixes
the seed pool, the pool draw is a **stable** sort, and a smoke test asserts both. The seed-pool sort is stable, which matters more than it sounds: the stability column it
sorts on is a placeholder zero for most variants, so without a stable sort the head of the
sort was decided by the numpy build rather than by the data.

## What the design cannot answer

- It does not rank protein language models as models. It ranks them as **features for a
  regressor in a low-`n` loop**, which is a different and narrower question.
- It does not measure wet-lab performance. Every "assay" is a lookup into a DMS table, and a
  real campaign's measurement noise, batch effects and synthesis constraints are absent.
- The separability claim is bounded by the design's own resolution. Differences between
  leading combinations below that bound are **not ruled out**; they are not resolved.
