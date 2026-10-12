# MLDEx - cost breakdown
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

import glob
import pandas as pd

files = glob.glob("results/mldex_master.shard*of40.csv")
frames = []
for f in files:
    try:
        frames.append(pd.read_csv(f, usecols=["run_id", "cycle", "wall_s"]))
    except Exception:
        pass
df = pd.concat(frames, ignore_index=True)
d = df.sort_values("cycle").drop_duplicates("run_id", keep="last").copy()
parts = d["run_id"].str.split("|", expand=True)
d["model"] = parts[2]
d["nstart"] = parts[3]
tot = d["wall_s"].sum()

print("runs={}  measured_compute={:.0f} core-hr".format(len(d), tot / 3600))
print()
print("=== by MODEL (share of measured compute) ===")
g = d.groupby("model")["wall_s"].agg(["sum", "mean", "count"]).sort_values("sum", ascending=False)
for m, r in g.iterrows():
    print("{:18s} {:5.1f}%  mean={:8.1f}s  n={}".format(
        m, r["sum"] / tot * 100, r["mean"], int(r["count"])))

print()
print("=== gaussian_process by n_start ===")
gp = d[d.model == "gaussian_process"].groupby("nstart")["wall_s"].agg(["sum", "mean", "count"])
for n, r in gp.iterrows():
    print("{:6s} {:5.1f}%  mean={:9.1f}s  n={}".format(
        n, r["sum"] / tot * 100, r["mean"], int(r["count"])))

print()
print("=== top cost cells (model x n_start) ===")
c = d.groupby(["model", "nstart"])["wall_s"].sum().sort_values(ascending=False).head(10)
for (m, n), v in c.items():
    print("{:18s} {:6s} {:5.1f}%".format(m, n, v / tot * 100))
