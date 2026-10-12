# 02 — Quickstart

Eight campaigns on one library, start to finish, in a few minutes on a laptop. It exercises
every stage the full benchmark uses — encoding, the MLDE loop, acquisition, the log format —
at a scale you can watch.

## 1. Get one library

```bash
bash scripts/01_get_data.sh
```

This downloads ProteinGym 1.3 from Zenodo (about 1.2 GB), checks the MD5 of each archive,
and copies out the 16 libraries named in `config/libraries.yaml`, verifying the variant count
of each against the recorded value. See [03 — Data](03-data.md).

## 2. Run the demo

```bash
bash scripts/02_demo.sh
```

The grid is `config/campaign_demo.json`: YAP1 (the smallest library, 10,075 variants), two
cheap representations (`one_hot`, `georgiev`), two regressors (`ridge`, `rf`), greedy and
random acquisition, one seed — eight campaigns of six cycles each.

Expect roughly half a minute per campaign and output like:

```
[campaign] 8 scenarios, 8 remaining (0 done)
[encode] YAP1/one_hot: 10075 variants (|seq|=504) ...
[campaign] COMPLETE

=== success ratio by acquisition ===
acquisition
greedy    1.0
random    0.0
```

Greedy finds a target on this library and random does not. That is the benchmark's cheapest
observation, visible in eight campaigns; the paper's claims rest on 557,143.

## 3. Look at what came out

```bash
head -2 results/demo/demo.csv
```

One row per cycle per campaign. The campaign's identity and its final outcome are denormalised
onto every row, so trajectories and end states both come out of this one file by
`groupby("run_id")`. That shape is why the whole corpus is a single long table.

## Knobs

| variable | default | effect |
|---|---|---|
| `MLDEX_JOBS` | 4 | parallel campaigns; each is pinned to one BLAS thread |
| `MLDEX_CYCLES` | 6 | cycle cap (the real campaigns use 40) |
| `MLDEX_DATA_DIR` | `data/libraries` | where the library CSVs live |

```bash
MLDEX_JOBS=8 MLDEX_CYCLES=10 bash scripts/02_demo.sh
```

## What the demo is not

It is one library, one seed, two representations and two regressors, with a cycle cap of 6.
Nothing in it is a result. In particular, the paper's finding that the leading
representation–regressor combinations are **not separable** is a statement about a 16-library
design, and a single-library demo cannot speak to it either way.

## Next

- [06 — Running campaigns](06-running-campaigns.md) to run a real grid.
- [09 — Reproducing the results](09-reproducing-the-results.md) to go from the published run log
  to every figure, without running a campaign at all. This is the cheap path, and for most
  readers it is the right one.
