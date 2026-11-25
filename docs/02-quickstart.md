# 02 Quickstart

This runs eight campaigns on one library, which takes a few minutes on a laptop. It goes
through every step the full benchmark uses (encoding, the MLDE loop, acquisition and the log
format), just on a much smaller scale.

## 1. Get the libraries

```bash
bash scripts/01_get_data.sh
```

This downloads ProteinGym 1.3 from Zenodo (about 1.2 GB), checks the MD5 of each archive,
and extracts the 16 libraries listed in `config/libraries.yaml`. The variant count of each
library is compared with the expected value. See [03 Data](03-data.md).

## 2. Run the demo

```bash
bash scripts/02_demo.sh
```

The grid is defined in `config/campaign_demo.json`: the YAP1 library (the smallest one, with
10,075 variants), two cheap representations (`one_hot`, `georgiev`), two regressors (`ridge`,
`rf`), greedy and random acquisition, and one seed. That gives eight campaigns of six cycles
each.

Each campaign takes roughly half a minute, and the output looks something like this:

```
[campaign] 8 scenarios, 8 remaining (0 done)
[encode] YAP1/one_hot: 10075 variants (|seq|=504) ...
[campaign] COMPLETE

=== success ratio by acquisition ===
acquisition
greedy    1.0
random    0.0
```

On this library greedy acquisition finds a target and random selection doesn't. That's the
simplest effect in the benchmark and already shows up with eight campaigns. The claims in the
paper are based on 557,143.

## 3. Look at the output

```bash
head -2 results/demo/demo.csv
```

There is one row per cycle per campaign. Each row also carries the campaign's settings and
its final outcome, so you can get both the trajectories and the end results from this one
file with `groupby("run_id")`. The full data set uses the same format, which is why it is a
single long table.

## Settings

| Variable | Default | Effect |
|---|---|---|
| `MLDEX_JOBS` | 4 | number of campaigns run in parallel; each uses one BLAS thread |
| `MLDEX_CYCLES` | 6 | maximum number of cycles (the real campaigns use 40) |
| `MLDEX_DATA_DIR` | `data/libraries` | location of the library CSVs |

```bash
MLDEX_JOBS=8 MLDEX_CYCLES=10 bash scripts/02_demo.sh
```

## What the demo can't tell you

It uses one library, one seed, two representations and two regressors, and stops after 6
cycles, so none of its numbers are results. For example, the paper finds that the best
representation and regressor combinations can't be told apart. That statement is about the
16-library design, and the demo says nothing about it either way.

## Next steps

- [06 Running campaigns](06-running-campaigns.md) if you want to run a real grid.
- [09 Reproducing the results](09-reproducing-the-results.md) to recompute the paper's
  results from the published run log without running any campaigns. This is much cheaper,
  and it is what most people will want.
