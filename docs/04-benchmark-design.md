# 04 Benchmark design

![Overview of the benchmark: the 16 landscapes, the four configuration choices that are
crossed, and the five-step campaign loop that every configuration goes through.](mldex-workflow.png)

## We evaluate campaigns, not predictions

ProteinGym and FLIP score models on held-out variants. MLDEx asks a different question:
starting from a small labelled set and a fixed experimental budget, does a given
configuration find a top variant? The unit of analysis is the campaign, i.e. one simulated
directed-evolution experiment on one library with one configuration. Its outcome is whether
it reached a target, not how well it ranked a test set. A configuration can rank a test set
well and still never find a target, which is why we measure these separately.

## The factorial design

Four choices are crossed in one balanced design. That way the effect of an experimental
choice can be compared directly with the effect of a modelling choice within the same study.

| Factor | Levels | Description |
|---|---|---|
| representation | 28 | how a variant is turned into a feature vector |
| regressor | 9 | the model fitted to those features |
| acquisition | 3 | `greedy`, `ei` (expected improvement), `random` |
| initial set `n_start` | 4 | 100, 200, 500, 1000 |
| batch size `n_gain` | 4 | 10, 20, 50, 100 |
| library | 16 | see [03 Data](03-data.md) |
| seed | 3 | 42, 43, 44 |

Representation and regressor are the modelling choices; batch size and initial-set size are
the experimental ones. Acquisition falls somewhere in between. Splitting them like this is
what allows the paper to compare the two kinds of choices.

### The 28 representations

| Family | Levels |
|---|---|
| one-hot | `one_hot` |
| substitution matrix | `blosum45` `blosum50` `blosum62` `blosum80` `blosum90` |
| physicochemical | `georgiev` `kidera` `physchem` |
| protein language model | `esm2_t33_650M` `prot_t5` `prost_t5` `ankh_base` `esmc_600m` |
| structure-based | `saprot_650m` `prosst` `venus_rem` `esm_if1` `proteinmpnn_probs` `slae` |
| site-restricted | `site:georgiev` `site:prot_t5` `site:esm2_t33_650M` `site:slae` |
| wild-type delta | `delta:georgiev` `delta:prot_t5` `delta:esm2_t33_650M` `delta:slae` |

`site:` keeps the per-residue features only at the mutated positions, and `delta:` uses the
difference from wild type at those positions. Both are cheap transformations of a base
representation, and we included them because they are cheap.

`esmc_600m` is part of the design but is left out of the separability analysis. Its
read-out layer was chosen per library on held-out data, whereas all the other language
models use their standard read-out. Comparing one tuned level against untuned ones would
answer a different question.

### The 9 regressors

`linear`, `ridge`, `elastic_net`, `svr`, `gaussian_process`, `rf`, `lightgbm`, `xgboost`,
`mlp`.

The hyperparameter search budget is scaled to the model: each regressor gets
`max(20, 10 × n_hyperparameters)` Optuna trials, so a model with six hyperparameters isn't
disadvantaged against one with none. This matters more than one might think. With a fixed
number of trials the models with large search spaces are tuned less well, which exaggerates
the differences between regressors and would bias the comparison between representations
and regressors.

`gaussian_process` was dropped partway through because it was too expensive, so its
coverage is uneven. It is excluded from all analyses; its 41,075 campaigns are in the log
but not used.

## Campaign protocol

1. Draw `n_start` variants uniformly at random from the library as the initial labelled set.
2. Fit the regressor on the chosen representation of those variants. Optuna hyperparameter
   search is repeated every 5 cycles.
3. Predict the unlabelled variants and let the acquisition function choose `n_gain` of them.
4. Look up their true scores and add them to the labelled set.
5. Stop when a target is found (success), after 10 cycles without improvement (plateau),
   or after 40 cycles.

### Endpoints

| Endpoint | Definition |
|---|---|
| primary | a variant in the library's top 0.1 percentile is found |
| secondary | a variant scoring at least 0.95 × the library maximum is found |

Both are recorded, but we use the primary endpoint throughout. The secondary threshold is a
fixed fraction of the maximum, which makes it much easier to reach on some libraries than
on others. The primary endpoint is also reported at fixed budgets, i.e. whether it was
reached within 100, 200 or 400 acquired assays. Without that, a campaign that used 4,000
assays and found a top-0.1% variant by chance would count as a success.

### Two exclusions, both made before treatment

- **Gaussian process** campaigns, as explained above.
- Campaigns whose **initial set already contained a target** before any model was trained.
  Because the initial draw is uniform, at `n_start = 1000` a top-0.1% variant is already
  included about 63% of the time. All arms of a scenario share the same draw, so excluding
  on it conditions on something fixed before treatment, not on an outcome.

This gives the populations used in the paper:

| Population | Campaigns |
|---|---|
| in the log | 557,143 |
| without Gaussian process | 516,068 |
| ... and no target in the initial set | 365,563 |
| ... and guided (greedy or EI) | 243,708 |

## Determinism

A campaign is fully determined by `(config, seed)`. `global_seed` in `config/factors.yaml`
fixes the seed pool, the initial draw uses a stable sort, and a smoke test checks both. The
stable sort is more important than it looks: the column it sorts on is a placeholder zero
for most variants, so with an unstable sort the variants at the top depended on the numpy
build rather than on the data.

## Limits of the design

- It doesn't rank protein language models as models. It ranks them as features for a
  regressor trained on few labels, which is a narrower question.
- It doesn't measure wet-lab performance. Each "assay" is a lookup in a DMS table, so
  measurement noise, batch effects and synthesis constraints of a real campaign are missing.
- The separability result is limited by the resolution of the design. Differences between
  the top combinations smaller than that are not ruled out; we simply can't resolve them.
