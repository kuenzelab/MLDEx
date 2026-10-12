# MLDEx - Pilot timing: measure real per-run wall-clock + peak RSS for representative
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Pilot timing: measure real per-run wall-clock + peak RSS for representative
cells, then extrapolate the full 540k grid. Uses the grid's ACTUAL config
(n_cycles=40, hpo_every=5, delta_excl=999) so the numbers transfer.

Runs on a Capella node: encodes prost_t5 (GPU) once, then times each run in its own
subprocess under /usr/bin/time -v for accurate per-run maxRSS. Writes
results/pilot_timings.csv and prints a table.
"""
import csv
import os
import re
import subprocess
import sys

HERE = os.path.dirname(__file__)
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
RESULTS = os.path.join(REPO, "mldex", "results")
PY = sys.executable

CHILD = r"""
import sys, time, resource
from mldex.simulation.data import encode_cached
from mldex.simulation.mlde import run_mlde, MLDEConfig
ds, emb, model, ns, ng, acq, seed = (sys.argv[1], sys.argv[2], sys.argv[3],
    int(sys.argv[4]), int(sys.argv[5]), sys.argv[6], int(sys.argv[7]))
_, X, y, ddg = encode_cached(ds, emb, verbose=False)
cfg = MLDEConfig(model=model, acquisition=acq, n_start=ns, n_gain=ng, n_cycles=40,
                 seed=seed, delta_excl=999.0, hpo_every=5)
t = time.perf_counter()
r = run_mlde(X, y, ddg, cfg)
wall = time.perf_counter() - t
rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss   # Linux: peak RSS in KB
print("PILOT_WALL=%.3f RSS_KB=%d STATUS=%s CYC=%d" % (wall, rss_kb, r["status"], r["cycles"]))
"""


def time_one(ds, emb, model, ns, ng, acq, seed):
    cmd = [PY, "-c", CHILD, ds, emb, model, str(ns), str(ng), acq, str(seed)]
    p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True,
                       env={**os.environ, "PYTHONNOUSERSITE": "1"})
    wall = status = cyc = rss_kb = None
    m = re.search(r"PILOT_WALL=([\d.]+) RSS_KB=(\d+) STATUS=(\S+) CYC=(\d+)", p.stdout)
    if m:
        wall, rss_kb, status, cyc = (float(m.group(1)), int(m.group(2)),
                                     m.group(3), int(m.group(4)))
    if wall is None:
        print(f"  [!] {ds}/{emb}/{model}/n{ns}/{acq} FAILED:\n{p.stdout[-500:]}\n{p.stderr[-800:]}")
    return wall, status, cyc, rss_kb


def main():
    """main.
    
    Notes:
        - 6 ei cells (prost_t5, n_start=3000) to measure the bootstrap penalty
    """
    os.makedirs(RESULTS, exist_ok=True)
    from mldex.simulation.data import encode_cached
    print("[pilot] encoding caches (prost_t5 uses GPU) ...", flush=True)
    for ds in ["PHOT", "YAP1"]:
        for emb in ["one_hot", "prost_t5"]:
            encode_cached(ds, emb)
            print(f"  cached {ds} x {emb}", flush=True)

    configs = []
    for ds in ["PHOT", "YAP1"]:
        for emb in ["prost_t5", "one_hot"]:
            for model in ["svr", "rf", "mlp"]:
                for ns in [100, 3000]:
                    configs.append((ds, emb, model, ns, 20, "greedy", 42))
    for ds in ["PHOT", "YAP1"]:
        for model in ["svr", "rf", "mlp"]:
            configs.append((ds, "prost_t5", model, 3000, 20, "ei", 42))

    out = os.path.join(RESULTS, "pilot_timings.csv")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "embedding", "model", "n_start", "n_gain",
                    "acquisition", "wall_s", "peak_rss_mb", "status", "cycles"])
        for i, c in enumerate(configs, 1):
            wall, status, cyc, rss = time_one(*c)
            rss_mb = round(rss / 1024, 1) if rss else None
            w.writerow([c[0], c[1], c[2], c[3], c[4], c[5],
                        round(wall, 2) if wall else "", rss_mb, status, cyc])
            fh.flush()
            print(f"[{i:2d}/{len(configs)}] {c[0]:4} {c[1]:8} {c[2]:4} n{c[3]:<4} "
                  f"{c[5]:6} -> wall={wall}s rss={rss_mb}MB status={status} cyc={cyc}",
                  flush=True)
    print(f"[pilot] wrote {out}")


if __name__ == "__main__":
    main()
