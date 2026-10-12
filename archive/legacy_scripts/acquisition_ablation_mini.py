# MLDEx - Scoped acquisition strategy ablation: GFP only, top-3 combos, nGain in {10, 50}, 5
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""
Scoped acquisition strategy ablation: GFP only, top-3 combos, nGain in {10, 50}, 5 seeds,
greedy (default) vs EI (Phase 1, Part C5). Tests whether "nGain dominates over embedding
choice" still holds under a non-greedy acquisition. Est. 6-10 h on an RTX 3070 Ti.

CLI ordering matches ddg_sensitivity_mini: acquisition is arg 11, delta_excl arg 12 (=0.5).
nGain is already part of benchmark_ID, but acquisition is NOT, so each acquisition gets its
own results subfolder and `run` is set to the seed to keep IDs unique.
"""
import subprocess
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.mini_experiment import run_one, summarise  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "Code" / "12_MAP_Benchmark_ZS_setup.py"
EXPERIMENT = "acquisition_ablation_mini"
DATASET = "GFP"
# prost_t5+svr needs precomputed GFP embeddings (absent locally) and is
# auto-skipped by run_one(); georgiev+svr and one_hot+rf run on-the-fly. The
# greedy-vs-EI contrast on those two otf combos is still a valid ablation.
TOP_3_COMBOS = [
    ("georgiev", "svr"),
    ("prost_t5", "svr"),
    ("one_hot", "rf"),
]
N_START = 500
N_GAIN_VALUES = [10, 50]
SEEDS = [42, 43, 44, 45, 46]
ACQUISITIONS = ["greedy", "EI"]
DELTA_EXCL = 0.5
PILOT_COMBO = ("georgiev", "svr")
PILOT_N_GAIN = 10
PILOT_SEED = 42


def build_command(repr_type, model_type, n_gain, acquisition, seed, results_sub, log_dir):
    tag = f"acqmini_{repr_type}_{model_type}_g{n_gain}_{acquisition}_s{seed}"
    return [
        sys.executable, str(SCRIPT),
        str(seed),                 # 1 run -> unique benchmark_ID per seed
        DATASET, repr_type, model_type,
        str(N_START), str(n_gain), tag,
        str(results_sub), str(log_dir),
        str(seed),                 # 10 seed
        acquisition,               # 11 acquisition
        str(DELTA_EXCL),           # 12 delta_excl
    ]


def iter_jobs(pilot=False):
    combos = [PILOT_COMBO] if pilot else TOP_3_COMBOS
    n_gain_values = [PILOT_N_GAIN] if pilot else N_GAIN_VALUES
    seeds = [PILOT_SEED] if pilot else SEEDS
    for repr_type, model_type in combos:
        for n_gain in n_gain_values:
            for acquisition in ACQUISITIONS:
                for seed in seeds:
                    yield repr_type, model_type, n_gain, acquisition, seed


def run_id_for(repr_type, model_type, n_gain, acquisition, seed):
    return (f"{EXPERIMENT}__{DATASET}__{repr_type}__{model_type}"
            f"__g{n_gain}__{acquisition}__s{seed}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true",
                        help="run one paired GFP combo/nGain/seed with greedy and EI")
    parser.add_argument("--no-resume", action="store_true",
                        help="re-run even runs with a terminal status")
    parser.add_argument("--dry-run", action="store_true",
                        help="record metadata and skip-checks but do not launch the benchmark")
    args = parser.parse_args(argv)

    base = REPO_ROOT / "Results" / EXPERIMENT
    jobs = list(iter_jobs(args.pilot))
    total = len(jobs)
    mode = "pilot" if args.pilot else "full"
    print(f"Scheduling {total} runs (GFP, combos={len(set((r, m) for r, m, _, _, _ in jobs))}, "
          f"nGain values={sorted(set(n for _, _, n, _, _ in jobs))}, "
          f"seeds={len(set(seed for _, _, _, _, seed in jobs))}, greedy vs EI; mode={mode})")

    results = []
    for i, (repr_type, model_type, n_gain, acquisition, seed) in enumerate(jobs, 1):
        results_sub = base / f"{acquisition}_g{n_gain}"
        log_dir = results_sub / "logs"
        results_sub.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        print(f"[{i}/{total}] {repr_type}+{model_type} g{n_gain} {acquisition} seed={seed}", flush=True)
        results.append(run_one(
            experiment=EXPERIMENT,
            run_id=run_id_for(repr_type, model_type, n_gain, acquisition, seed),
            build_command=build_command,
            build_args=(repr_type, model_type, n_gain, acquisition, seed, results_sub, log_dir),
            results_sub=results_sub, log_dir=log_dir,
            dataset=DATASET, embedding=repr_type, model=model_type,
            n_start=N_START, n_gain=n_gain, seed=seed,
            acquisition=acquisition, delta_excl=DELTA_EXCL,
            resume=not args.no_resume, dry_run=args.dry_run,
        ))

    summarise(results)
    print("\nAggregate with: python analysis/aggregate_acquisition_ablation.py")


if __name__ == "__main__":
    main()
