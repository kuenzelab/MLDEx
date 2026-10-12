# MLDEx - Aggregate Phase 3 PHOT delta-delta-G sensitivity mini-experiment runs
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""
Aggregate Phase 3 PHOT delta-delta-G sensitivity mini-experiment runs.

Reads:
    Results/ddg_sensitivity_mini/delta_*/fin_*/run_config.json
    Results/ddg_sensitivity_mini/delta_*/fin_*/*.log

Writes:
    analysis/output/ddg_sensitivity_runs.csv
    analysis/output/ddg_sensitivity_summary.csv
    analysis/output/ddg_sensitivity_mcnemar.csv
    Plots/phase3/ddg_sensitivity_PHOT.svg
    Plots/phase3/ddg_sensitivity_PHOT.html
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.bootstrap_significance import (  # noqa: E402
    bootstrap_success_ratio_ci,
    exact_mcnemar_p,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE = REPO_ROOT / "Results" / "ddg_sensitivity_mini"
OUT_DIR = REPO_ROOT / "analysis" / "output"
PLOT_DIR = REPO_ROOT / "Plots" / "phase3"
RUNS_OUT = OUT_DIR / "ddg_sensitivity_runs.csv"
SUMMARY_OUT = OUT_DIR / "ddg_sensitivity_summary.csv"
MCNEMAR_OUT = OUT_DIR / "ddg_sensitivity_mcnemar.csv"
PLOT_SVG = PLOT_DIR / "ddg_sensitivity_PHOT.svg"
PLOT_HTML = PLOT_DIR / "ddg_sensitivity_PHOT.html"
MODELS = ["elastic_net", "xgboost_rf", "lightgbm", "xgboost", "linear", "svr", "rf", "fnn"]


def parse_embedding_model(run_name: str):
    """fin_PHOT_prost_t5_rf_nGain20_... -> ('prost_t5', 'rf')."""
    core = run_name[4:] if run_name.startswith("fin_") else run_name
    core = core.split("_nGain")[0]
    parts = core.split("_", 1)
    rest = parts[1] if len(parts) > 1 else parts[0]
    for model in sorted(MODELS, key=len, reverse=True):
        if rest.endswith("_" + model):
            return rest[: -len(model) - 1], model
    return rest, "unknown"


def run_success(run_dir: Path):
    """True/False from run_config.json or Benchmark_Result log; None if no verdict exists."""
    config = run_dir / "run_config.json"
    if config.exists():
        payload = json.loads(config.read_text())
        if payload.get("status") in {"success", "failure"}:
            return payload["status"] == "success"
    for log in run_dir.glob("*.log"):
        text = log.read_text(errors="ignore")
        match = re.search(r"Benchmark_Result:\s*(.*)", text)
        if match:
            return "target score achieved" in match.group(1).lower()
    return None


def _read_config(run_dir: Path) -> dict[str, object]:
    config = run_dir / "run_config.json"
    return json.loads(config.read_text()) if config.exists() else {}


def _log_result(run_dir: Path) -> str | None:
    for log in run_dir.glob("*.log"):
        text = log.read_text(errors="ignore")
        match = re.search(r"Benchmark_Result:\s*(.*)", text)
        if match:
            return match.group(1).strip()
    return None


def collect_runs(base: Path = BASE) -> pd.DataFrame:
    rows = []
    if not base.exists():
        return pd.DataFrame()
    for delta_dir in sorted(base.glob("delta_*")):
        delta = float(delta_dir.name.split("delta_")[1])
        for run_dir in sorted(delta_dir.glob("fin_*")):
            if not run_dir.is_dir():
                continue
            cfg = _read_config(run_dir)
            embedding, model = parse_embedding_model(run_dir.name)
            success = run_success(run_dir)
            final_cycle = cfg.get("final_cycle")
            status = cfg.get("status")
            if status not in {"success", "failure"} and success is not None:
                status = "success" if success else "failure"
            rows.append(
                {
                    "dataset": cfg.get("dataset", "PHOT"),
                    "embedding": cfg.get("embedding", embedding),
                    "model": cfg.get("model", model),
                    "n_start": cfg.get("n_start"),
                    "n_gain": cfg.get("n_gain"),
                    "seed": cfg.get("seed"),
                    "delta_excl": cfg.get("delta_excl", delta),
                    "status": status,
                    "success": float(success) if success is not None else np.nan,
                    "terminal": bool(status in {"success", "failure"}),
                    "cycles_to_success": final_cycle if success else np.nan,
                    "final_cycle": final_cycle,
                    "censored_failure": bool(status == "failure"),
                    "best_discovered_score": cfg.get("best_discovered_score"),
                    "available_target_mutants": cfg.get("available_target_mutants"),
                    "library_size": cfg.get("library_size"),
                    "cause_of_termination": cfg.get("cause_of_termination", _log_result(run_dir)),
                    "run_dir": str(run_dir.relative_to(REPO_ROOT)),
                }
            )
    return pd.DataFrame(rows)


def summarize_runs(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["dataset", "embedding", "model", "n_start", "n_gain", "delta_excl"]
    for keys, group in df.groupby(group_cols, dropna=False):
        terminal = group[group["terminal"]].copy()
        if terminal.empty:
            continue
        obs, lo, hi = bootstrap_success_ratio_ci(terminal["success"].to_numpy(dtype=float))
        rows.append(
            {
                **dict(zip(group_cols, keys)),
                "n_runs": int(len(group)),
                "terminal_runs": int(len(terminal)),
                "successes": int(terminal["success"].sum()),
                "failures": int((terminal["success"] == 0).sum()),
                "success_rate": obs,
                "ci_low": lo,
                "ci_high": hi,
                "median_cycles_to_success": terminal["cycles_to_success"].median(skipna=True),
                "censored_failures": int(terminal["censored_failure"].sum()),
                "best_discovered_score": terminal["best_discovered_score"].max(),
                "available_target_mutants": terminal["available_target_mutants"].max(),
                "library_size": terminal["library_size"].max(),
            }
        )
    return pd.DataFrame(rows).sort_values(["dataset", "embedding", "model", "delta_excl"])


def paired_mcnemar(df: pd.DataFrame) -> pd.DataFrame:
    terminal = df[df["terminal"]].copy()
    if terminal.empty:
        return pd.DataFrame()
    rows = []
    index_cols = ["dataset", "embedding", "model", "n_start", "n_gain"]
    for keys, group in terminal.groupby(index_cols, dropna=False):
        pivot = group.pivot_table(index="seed", columns="delta_excl", values="success", aggfunc="first")
        if 0.5 not in pivot.columns or 999.0 not in pivot.columns:
            continue
        paired = pivot[[0.5, 999.0]].dropna()
        if paired.empty:
            continue
        filtered = paired[0.5].astype(int).to_numpy()
        unfiltered = paired[999.0].astype(int).to_numpy()
        b_count, c_count, p_value = exact_mcnemar_p(filtered, unfiltered)
        rows.append(
            {
                **dict(zip(index_cols, keys)),
                "n_paired": int(len(paired)),
                "filtered_success_rate": float(filtered.mean()),
                "unfiltered_success_rate": float(unfiltered.mean()),
                "absolute_success_rate_diff_unfiltered_minus_filtered": float(
                    unfiltered.mean() - filtered.mean()
                ),
                "paired_seed_level_diff_mean": float((unfiltered - filtered).mean()),
                "filtered_success_unfiltered_failure": b_count,
                "filtered_failure_unfiltered_success": c_count,
                "p_value": p_value,
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        reject, p_adj, _, _ = multipletests(out["p_value"], method="holm")
        out["p_adj_holm"] = p_adj
        out["significant_at_0.05"] = reject
    return out


def write_plot(summary: pd.DataFrame) -> None:
    if summary.empty:
        return
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig = go.Figure()
    for delta, group in summary.groupby("delta_excl"):
        labels = group["embedding"] + "-" + group["model"]
        fig.add_trace(
            go.Bar(
                x=labels,
                y=group["success_rate"],
                name=f"delta_excl={delta:g}",
                error_y=dict(
                    type="data",
                    array=(group["ci_high"] - group["success_rate"]).clip(lower=0),
                    arrayminus=(group["success_rate"] - group["ci_low"]).clip(lower=0),
                ),
                customdata=np.stack(
                    [
                        group["terminal_runs"],
                        group["best_discovered_score"],
                        group["available_target_mutants"],
                    ],
                    axis=1,
                ),
                hovertemplate=(
                    "%{x}<br>Success rate %{y:.3f}<br>"
                    "Terminal runs %{customdata[0]}<br>"
                    "Best score %{customdata[1]:.3f}<br>"
                    "Target mutants %{customdata[2]}<extra>%{fullData.name}</extra>"
                ),
            )
        )
    fig.update_layout(
        title="PHOT delta-delta-G filter sensitivity",
        xaxis_title="Representation-model",
        yaxis_title="Success rate",
        template="plotly_white",
        barmode="group",
        width=900,
        height=560,
        margin=dict(l=70, r=30, t=70, b=110),
    )
    fig.update_yaxes(range=[0, 1])
    fig.write_image(str(PLOT_SVG))
    fig.write_html(str(PLOT_HTML), include_plotlyjs=True, full_html=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = collect_runs()
    if runs.empty:
        print(f"No completed mini results at {BASE}. Run analysis/ddg_sensitivity_mini.py first.")
        return
    summary = summarize_runs(runs)
    mcnemar = paired_mcnemar(runs)
    runs.to_csv(RUNS_OUT, index=False)
    summary.to_csv(SUMMARY_OUT, index=False)
    mcnemar.to_csv(MCNEMAR_OUT, index=False)
    write_plot(summary)
    print(runs.to_string(index=False))
    print(f"\nWrote {RUNS_OUT}")
    print(f"Wrote {SUMMARY_OUT}")
    print(f"Wrote {MCNEMAR_OUT}")
    if PLOT_SVG.exists():
        print(f"Wrote {PLOT_SVG}")
        print(f"Wrote {PLOT_HTML}")


if __name__ == "__main__":
    main()
