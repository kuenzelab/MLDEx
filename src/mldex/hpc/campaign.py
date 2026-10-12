# MLDEx - mldex JCIM campaign: the full grid + a walltime-aware, requeue-friendly CLI
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""mldex JCIM campaign: the full grid + a walltime-aware, requeue-friendly CLI.

Modes:
  --estimate       print grid size and a rough walltime estimate, then exit
  --encode-only    build every (dataset, embedding) cache and exit (the GPU job)
  (default)        run the campaign with a time budget; exit 0 if the whole
                   campaign is complete, exit 75 (EX_TEMPFAIL) if more remains
                   so the SLURM script requeues.

The grid is a plain dict; override it with `--grid campaign.json` (same keys as
`mldex.simulation.runner.build_grid`). Everything is resume-safe via the single master
CSV, so requeueing never recomputes finished runs.

Notes:
    - pooling, advanced acquisition, unfiltered ddG). One deliberate deviation from the
    - thesis: periodic HPO (hpo_every=5), not the thesis's per-cycle 25-trial tuning —
    - that was its dominant cost and defeats the "faster" goal; results stay
    - The full union of every thesis value x every extension is ~3.2M scenarios
    - (infeasible), so the *comparison/repeat* axes are trimmed to fit ~2-3 weeks on one
    - node while the SCIENTIFIC axes (embeddings x regressors x n_start x n_gain) keep
    - [baseline]+ei[advanced]; ucb/thompson left for a later ablation), hpo
      per-cycle->5.
    - periodic (thesis per-cycle approx)
"""
import argparse
import json
import os
import sys

from ..simulation.runner import DEFAULT_CSV, build_grid, run_campaign, encode_cached, summarize

EX_REQUEUE = 75


THESIS_DESCRIPTORS = ["one_hot", "georgiev", "blosum45", "blosum50", "blosum62",
                      "blosum80", "blosum90"]
THESIS_PLMS = ["esmc_600m", "prost_t5", "proteinmpnn_probs"]
EXTRA_DESCRIPTORS = ["physchem", "kidera"]
EXTRA_PLMS = ["esm2_t33_650M", "prot_t5", "ankh_base", "saprot_650m",
              "esm_if1", "prosst", "venus_rem"]
SITEDELTA_EMBEDDINGS = ["site:esm2_t33_650M", "delta:esm2_t33_650M",
                        "site:prot_t5", "delta:prot_t5",
                        "site:georgiev", "delta:georgiev"]

CAMPAIGN = dict(
    datasets=["GFP", "PHOT", "RASK", "YAP1"],
    embeddings=(THESIS_DESCRIPTORS + THESIS_PLMS + EXTRA_DESCRIPTORS
                + EXTRA_PLMS + SITEDELTA_EMBEDDINGS),
    models=["linear", "ridge", "svr", "rf", "lightgbm", "xgboost",
            "elastic_net", "mlp", "gaussian_process"],
    n_start=[100, 200, 500, 1000, 3000],
    n_gain=[10, 20, 50, 100],
    acquisitions=["greedy", "random", "ei"],
    seeds=[42, 43, 44, 45, 46],
    delta_excl=[0.5, 999.0],
    start=["ddg"],
    hpo_every=[5],
)


def load_grid(path):
    if not path:
        return CAMPAIGN
    with open(path) as fh:
        return json.load(fh)


def estimate(grid, per_run_s):
    n = len(build_grid(grid))
    core_h = n * per_run_s / 3600.0
    print(f"[estimate] {n} scenarios")
    for nj in (16, 32, 64, 128):
        print(f"  ~{core_h / nj:6.1f} node-hours at {nj} parallel runs "
              f"({core_h / nj / 24:.2f} node-days) @ {per_run_s:.0f}s/run")
    print("  (per-run seconds is a guess; measure with a --estimate calibration run)")
    return n


def encode_only(grid, shard=None):
    """encode_only.
    
    Notes:
        - every (dataset, embedding) cache is one independent file, so we can split
        - the work across GPU nodes: shard i of K builds pairs[i::K]. Disjoint pairs,
        - and encode_cached skips any cache already on disk, so this is resume-safe
    """
    pairs = [(ds, emb) for ds in grid["datasets"] for emb in grid["embeddings"]]
    if shard:
        i, K = shard
        pairs = pairs[i::K]
        print(f"[encode] shard {i}/{K}: {len(pairs)} of "
              f"{len(grid['datasets']) * len(grid['embeddings'])} pairs", flush=True)
    else:
        print(f"[encode] building caches for {len(grid['datasets'])} datasets x "
              f"{len(grid['embeddings'])} embeddings", flush=True)
    for ds, emb in pairs:
        try:
            encode_cached(ds, emb)
            print(f"  [ok] {ds} x {emb}", flush=True)
        except Exception as e:
            print(f"  [skip] {ds} x {emb}: {type(e).__name__}: {e}", flush=True)


def main(argv=None):
    """main.
    
    Notes:
        - sharding: shard i of K takes 1/K of the work (encode pairs, or run scenarios)
    """
    ap = argparse.ArgumentParser(description="mldex JCIM campaign runner")
    ap.add_argument("--grid", default=None, help="campaign.json overriding the default grid")
    ap.add_argument("--out", default=DEFAULT_CSV, help="master CSV path")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--n-cycles", type=int, default=40)
    ap.add_argument("--chunk-size", type=int, default=64,
                    help="scenarios per checkpoint flush")
    ap.add_argument("--time-budget-s", type=int,
                    default=int(os.environ.get("MLDEX_TIME_BUDGET_S", "0")) or None,
                    help="stop & signal requeue after this many seconds (0/unset = run to completion)")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--per-run-s", type=float, default=30.0, help="for --estimate")
    ap.add_argument("--encode-only", action="store_true")
    ap.add_argument("--preflight", action="store_true",
                    help="report which grid embeddings/models run vs skip in this env")
    ap.add_argument("--no-precompute", action="store_true",
                    help="trust existing caches; skip the all-grid cache validation pass")
    ap.add_argument("--shard", default=os.environ.get("MLDEX_SHARD"),
                    help="'i/K' — run only shard i of K (own CSV), for multi-node parallelism")
    ap.add_argument("--merge", action="store_true",
                    help="concat all shard CSVs (out.shard*.csv) into --out and exit")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args(argv)

    grid = load_grid(args.grid)
    if args.preflight:
        from .preflight import report
        report(grid); return 0
    if args.merge:
        import glob
        import pandas as pd
        parts = sorted(glob.glob(args.out.replace(".csv", ".shard*.csv")))
        if not parts:
            print(f"[merge] no shard CSVs matching {args.out.replace('.csv', '.shard*.csv')}")
            return 1
        df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        df = df.sort_values("cycle").drop_duplicates(["run_id", "cycle"])
        df.to_csv(args.out, index=False)
        print(f"[merge] {len(parts)} shards -> {args.out}  ({len(df)} rows, "
              f"{df['run_id'].nunique()} runs)")
        return 0
    if args.estimate:
        estimate(grid, args.per_run_s); return 0
    if args.summarize:
        summarize(args.out); return 0

    shard = None
    if args.shard:
        i, K = (int(x) for x in args.shard.split("/"))
        shard = (i, K)

    if args.encode_only:
        encode_only(grid, shard=shard); return 0

    out = None
    if shard:
        i, K = shard
        out = args.out.replace(".csv", f".shard{i}of{K}.csv")
        # A sub-shard runs part of shard i's OWN scenarios (MLDEX_SUBSHARD, see
        # runner._in_shard). It must not share the parent's CSV or M writers would race
        # on one file. The name keeps the .shard*.csv shape so --merge still globs it.
        sub = os.environ.get("MLDEX_SUBSHARD", "").strip()
        if sub:
            j, M = (int(x) for x in sub.split("/"))
            out = out.replace(".csv", f".sub{j}of{M}.csv")
            print(f"[campaign] shard {i}/{K} subshard {j}/{M} -> {out}", flush=True)
        else:
            print(f"[campaign] shard {i}/{K} -> {out}", flush=True)
    res = run_campaign(grid, out_csv=(out or args.out), n_jobs=args.n_jobs,
                       n_cycles=args.n_cycles, time_budget_s=args.time_budget_s,
                       chunk_size=args.chunk_size, shard=shard,
                       precompute=not args.no_precompute)
    print(f"[campaign] result: {res}", flush=True)
    if not res["complete"]:
        print(f"[campaign] incomplete -> exit {EX_REQUEUE} (requeue)", flush=True)
        return EX_REQUEUE
    print("[campaign] COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
