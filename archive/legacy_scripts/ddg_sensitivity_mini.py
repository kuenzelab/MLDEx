# MLDEx - Scoped ΔΔG sensitivity check: PHOT only, top-5 combos, ONE (nStart, nGain), 5 seeds,
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""
Scoped ΔΔG sensitivity check: PHOT only, top-5 combos, ONE (nStart, nGain), 5 seeds,
filter on (delta_excl=0.5) vs effectively off (delta_excl=999.0).

Runs the real benchmark loop locally (bounded scope). PLM encodings are cached from the
main benchmark, so only training cost applies. Est. 4-8 h on an RTX 3070 Ti.

CLI ordering (Phase-1 + Phase-2):
    argv: run dataset repr model nStart nGain arrayID resultsDir logDir seed acquisition delta_excl
            1    2      3    4     5      6     7        8          9      10   11(arg)    12(arg)
delta_excl is therefore the LAST argument; acquisition stays at arg 11 (Phase 1).

Collision avoidance: delta_excl is NOT part of benchmark_ID, so each delta value gets its
own results subfolder, and the benchmark `run` field is set to the seed to keep IDs unique
across seeds.
"""
import subprocess
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.mini_experiment import run_one, summarise  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "Code" / "12_MAP_Benchmark_ZS_setup.py"
EXPERIMENT = "ddg_sensitivity_mini"
DATASET = "PHOT"
# Local execution has NO precomputed PLM embeddings on disk, so the published
# PHOT top-5 (prost_t5+rf, esmc_600m+lightgbm/rf, ...) cannot run here. We use
# the top on-the-fly (otf) PHOT combos from the legacy ranking instead; any PLM
# combo passed in is auto-skipped (status=skipped_unavailable) by run_one().
TOP_5_COMBOS = [
    ("georgiev", "elastic_net"),
    ("georgiev", "rf"),
    ("one_hot", "rf"),
    ("blosum90", "rf"),
    ("blosum50", "lightgbm"),
]
N_START = 500
N_GAIN = 20
SEEDS = [42, 43, 44, 45, 46]
DELTA_EXCL_VALUES = [0.5, 999.0]   # 0.5 = current filter, 999.0 = effectively no filter
ACQUISITION = "greedy"
PILOT_COMBO = ("georgiev", "elastic_net")
PILOT_SEED = 42


def build_command(repr_type, model_type, delta_excl, seed, results_sub, log_dir):
    tag = f"ddgmini_{repr_type}_{model_type}_delta{delta_excl}_seed{seed}"
    return [
        sys.executable, str(SCRIPT),
        str(seed),                 # 1 run  -> unique benchmark_ID per seed
        DATASET, repr_type, model_type,
        str(N_START), str(N_GAIN), tag,
        str(results_sub), str(log_dir),
        str(seed),                 # 10 seed
        ACQUISITION,               # 11 acquisition (Phase 1)
        str(delta_excl),           # 12 delta_excl (Phase 2) -- LAST arg
    ]


def iter_jobs(pilot=False):
    combos = [PILOT_COMBO] if pilot else TOP_5_COMBOS
    seeds = [PILOT_SEED] if pilot else SEEDS
    for repr_type, model_type in combos:
        for delta_excl in DELTA_EXCL_VALUES:
            for seed in seeds:
                yield repr_type, model_type, delta_excl, seed


def run_id_for(repr_type, model_type, delta_excl, seed):
    return f"{EXPERIMENT}__{DATASET}__{repr_type}__{model_type}__d{delta_excl}__s{seed}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true",
                        help="run one paired PHOT combo/seed with and without the ddG filter")
    parser.add_argument("--no-resume", action="store_true",
                        help="re-run even runs with a terminal status")
    parser.add_argument("--dry-run", action="store_true",
                        help="record metadata and skip-checks but do not launch the benchmark")
    args = parser.parse_args(argv)

    base = REPO_ROOT / "Results" / EXPERIMENT
    jobs = list(iter_jobs(args.pilot))
    total = len(jobs)
    mode = "pilot" if args.pilot else "full"
    print(f"Scheduling {total} runs (PHOT, nStart={N_START}, nGain={N_GAIN}, "
          f"combos={len(set((r, m) for r, m, _, _ in jobs))}, "
          f"seeds={len(set(seed for _, _, _, seed in jobs))}, "
          f"with/without ΔΔG filter; mode={mode})")

    results = []
    for i, (repr_type, model_type, delta_excl, seed) in enumerate(jobs, 1):
        results_sub = base / f"delta_{delta_excl}"
        log_dir = results_sub / "logs"
        results_sub.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        print(f"[{i}/{total}] {repr_type}+{model_type} delta={delta_excl} seed={seed}", flush=True)
        results.append(run_one(
            experiment=EXPERIMENT,
            run_id=run_id_for(repr_type, model_type, delta_excl, seed),
            build_command=build_command,
            build_args=(repr_type, model_type, delta_excl, seed, results_sub, log_dir),
            results_sub=results_sub, log_dir=log_dir,
            dataset=DATASET, embedding=repr_type, model=model_type,
            n_start=N_START, n_gain=N_GAIN, seed=seed,
            acquisition=ACQUISITION, delta_excl=delta_excl,
            resume=not args.no_resume, dry_run=args.dry_run,
        ))

    summarise(results)
    print("\nAggregate with: python analysis/aggregate_ddg_sensitivity.py")


if __name__ == "__main__":
    main()
