#!/usr/bin/env python
# MLDEx - WINDOW C orchestrator: finalize corrected results (Part 13)
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""WINDOW C orchestrator: finalize corrected results (Part 13).

Given ``Results/corrected_hpc/runs_results_final.csv`` (from
regenerate_corrected_csv.py), this:
  1. runs jcim_statistics.py with --label corrected_hpc_final;
  2. writes analysis/output/selected_top8_combos.csv from the CORRECTED Stage 1
     (top-8 combos by conservative success) — this is what Gate 2 prefers;
  3. prints the exact next commands (Top8 manifest, crossover, final figures).

Refuses politely (nonzero exit) if the corrected CSV is absent. Never derives
Top8 from legacy results.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
CORRECTED_CSV = REPO_ROOT / "Results" / "corrected_hpc" / "runs_results_final.csv"
OUT_DIR = REPO_ROOT / "analysis" / "output"
TOP8_OUT = OUT_DIR / "selected_top8_combos.csv"
LEGACY_CSV = REPO_ROOT / "Results" / "runs_results_final.csv"  # never used here


def write_selected_top8(df: pd.DataFrame, n=8):
    stage1 = df[df["stage"] == "stage1"] if "stage" in df.columns else df
    if stage1.empty:
        stage1 = df  # fall back to all corrected runs if stage is unlabeled
    stage1 = stage1.copy()
    stage1["succ"] = (stage1["result"].astype(str).str.lower() == "success").astype(int)
    ranked = (stage1.groupby(["embedding", "model"])["succ"]
              .agg(["mean", "size"]).sort_values(["mean", "size"], ascending=False))
    top = ranked.head(n).reset_index().rename(columns={"mean": "success_ratio", "size": "n_runs"})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    top.to_csv(TOP8_OUT, index=False)
    return top


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=str(CORRECTED_CSV))
    ap.add_argument("--label", default="corrected_hpc_final")
    ap.add_argument("--skip-stats", action="store_true")
    args = ap.parse_args(argv)

    corrected = Path(args.input)
    if not corrected.exists():
        print(f"[finalize] REFUSING: corrected results not found at {corrected}.\n"
              f"  Run WINDOW B, then tools/regenerate_corrected_csv.py first.\n"
              f"  This orchestrator never finalizes from legacy outputs.", file=sys.stderr)
        return 2

    df = pd.read_csv(corrected)
    if not args.skip_stats:
        print("[finalize] running corrected statistics ...")
        subprocess.run([sys.executable, str(REPO_ROOT / "analysis" / "jcim_statistics.py"),
                        "--input", str(corrected), "--label", args.label], check=True)

    top = write_selected_top8(df)
    print(f"[finalize] wrote {TOP8_OUT} (top {len(top)} combos from corrected Stage 1):")
    print(top.to_string(index=False))

    print("\n[finalize] EXACT NEXT COMMANDS:")
    print("  python tools/jcim_prepare.py make-manifest --stage top8_full   # now Gate 2 uses corrected Top8")
    print("  bash scripts/hpc/submit_manifest.sh analysis/manifests/top8_full_cpu_heavy.csv")
    print("  python analysis/zs_vs_supervised_crossover.py   # pool-matched NDCG crossover")
    print("  python analysis/inference_spearman_trajectories.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
