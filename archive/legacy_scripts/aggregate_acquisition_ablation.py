# MLDEx - Aggregate Phase 3 GFP acquisition ablation mini-experiment runs
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""
Aggregate Phase 3 GFP acquisition ablation mini-experiment runs.

Writes:
    analysis/output/acquisition_ablation_runs.csv
    analysis/output/acquisition_ablation_summary.csv
    analysis/output/acquisition_ablation_paired_tests.csv
    Plots/phase3/acquisition_ablation_GFP.svg
    Plots/phase3/acquisition_ablation_GFP.html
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
from analysis.aggregate_ddg_sensitivity import parse_embedding_model, run_success  # noqa: E402
from analysis.bootstrap_significance import (  # noqa: E402
    bootstrap_success_ratio_ci,
    exact_mcnemar_p,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE = REPO_ROOT / "Results" / "acquisition_ablation_mini"
OUT_DIR = REPO_ROOT / "analysis" / "output"
PLOT_DIR = REPO_ROOT / "Plots" / "phase3"
RUNS_OUT = OUT_DIR / "acquisition_ablation_runs.csv"
SUMMARY_OUT = OUT_DIR / "acquisition_ablation_summary.csv"
TESTS_OUT = OUT_DIR / "acquisition_ablation_paired_tests.csv"
PLOT_SVG = PLOT_DIR / "acquisition_ablation_GFP.svg"
PLOT_HTML = PLOT_DIR / "acquisition_ablation_GFP.html"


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
    for sub in sorted(base.glob("*_g*")):
        match = re.match(r"(.+)_g(\d+)$", sub.name)
        if not match:
            continue
        acquisition, n_gain = match.group(1), int(match.group(2))
        for run_dir in sorted(sub.glob("fin_*")):
            if not run_dir.is_dir():
                continue
            cfg = _read_config(run_dir)
            embedding, model = parse_embedding_model(run_dir.name)
            success = run_success(run_dir)
            status = cfg.get("status")
            if status not in {"success", "failure"} and success is not None:
                status = "success" if success else "failure"
            rows.append(
                {
                    "dataset": cfg.get("dataset", "GFP"),
                    "embedding": cfg.get("embedding", embedding),
                    "model": cfg.get("model", model),
                    "n_start": cfg.get("n_start"),
                    "n_gain": cfg.get("n_gain", n_gain),
                    "seed": cfg.get("seed"),
                    "acquisition": cfg.get("acquisition", acquisition),
                    "status": status,
                    "success": float(success) if success is not None else np.nan,
                    "terminal": bool(status in {"success", "failure"}),
                    "cycles_to_success": cfg.get("final_cycle") if success else np.nan,
                    "final_cycle": cfg.get("final_cycle"),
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
    group_cols = ["dataset", "embedding", "model", "n_start", "n_gain", "acquisition"]
    for keys, group in df.groupby(group_cols, dropna=False):
        terminal = group[group["terminal"]].copy()
        if terminal.empty:
            continue
        obs, lo, hi = bootstrap_success_ratio_ci(terminal["success"].to_numpy(dtype=float))
        cycles = terminal.loc[terminal["success"] == 1, "cycles_to_success"]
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
                "median_cycles_to_success": cycles.median(skipna=True) if len(cycles) else np.nan,
                "mean_cycles_to_success": cycles.mean(skipna=True) if len(cycles) else np.nan,
                "censored_failures": int(terminal["censored_failure"].sum()),
                "best_discovered_score": terminal["best_discovered_score"].max(),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["dataset", "embedding", "model", "n_gain", "acquisition"]
    )


def _paired_test_rows(
    df: pd.DataFrame,
    index_cols: list[str],
    compare_col: str,
    low_value,
    high_value,
    effect_name: str,
) -> list[dict[str, object]]:
    rows = []
    for keys, group in df.groupby(index_cols, dropna=False):
        pivot = group.pivot_table(index="seed", columns=compare_col, values="success", aggfunc="first")
        if low_value not in pivot.columns or high_value not in pivot.columns:
            continue
        paired = pivot[[low_value, high_value]].dropna()
        if paired.empty:
            continue
        low = paired[low_value].astype(int).to_numpy()
        high = paired[high_value].astype(int).to_numpy()
        b_count, c_count, p_value = exact_mcnemar_p(low, high)
        rows.append(
            {
                **dict(zip(index_cols, keys)),
                "effect": effect_name,
                "comparison": f"{high_value}_minus_{low_value}",
                "n_paired": int(len(paired)),
                "low_value": low_value,
                "high_value": high_value,
                "low_success_rate": float(low.mean()),
                "high_success_rate": float(high.mean()),
                "absolute_success_rate_diff_high_minus_low": float(high.mean() - low.mean()),
                "paired_seed_level_diff_mean": float((high - low).mean()),
                "low_success_high_failure": b_count,
                "low_failure_high_success": c_count,
                "p_value": p_value,
            }
        )
    return rows


def paired_tests(df: pd.DataFrame) -> pd.DataFrame:
    terminal = df[df["terminal"]].copy()
    if terminal.empty:
        return pd.DataFrame()
    rows = []
    rows.extend(
        _paired_test_rows(
            terminal,
            ["dataset", "embedding", "model", "n_start", "n_gain"],
            "acquisition",
            "greedy",
            "EI",
            "acquisition",
        )
    )
    for acq, group in terminal.groupby("acquisition", dropna=False):
        n_gains = sorted(group["n_gain"].dropna().unique())
        if len(n_gains) < 2:
            continue
        rows.extend(
            _paired_test_rows(
                group,
                ["dataset", "embedding", "model", "n_start", "acquisition"],
                "n_gain",
                n_gains[0],
                n_gains[-1],
                "n_gain",
            )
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
    for acquisition, group in summary.groupby("acquisition"):
        labels = group["embedding"] + "-" + group["model"] + " g" + group["n_gain"].astype(str)
        fig.add_trace(
            go.Bar(
                x=labels,
                y=group["success_rate"],
                name=acquisition,
                error_y=dict(
                    type="data",
                    array=(group["ci_high"] - group["success_rate"]).clip(lower=0),
                    arrayminus=(group["success_rate"] - group["ci_low"]).clip(lower=0),
                ),
                customdata=np.stack(
                    [
                        group["terminal_runs"],
                        group["median_cycles_to_success"].fillna(-1),
                        group["best_discovered_score"],
                    ],
                    axis=1,
                ),
                hovertemplate=(
                    "%{x}<br>Success rate %{y:.3f}<br>"
                    "Terminal runs %{customdata[0]}<br>"
                    "Median cycles %{customdata[1]}<br>"
                    "Best score %{customdata[2]:.3f}<extra>%{fullData.name}</extra>"
                ),
            )
        )
    fig.update_layout(
        title="GFP acquisition ablation",
        xaxis_title="Representation-model and nGain",
        yaxis_title="Top-variant recovery success rate",
        template="plotly_white",
        barmode="group",
        width=960,
        height=560,
        margin=dict(l=70, r=30, t=70, b=120),
    )
    fig.update_yaxes(range=[0, 1])
    fig.write_image(str(PLOT_SVG))
    fig.write_html(str(PLOT_HTML), include_plotlyjs=True, full_html=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = collect_runs()
    if runs.empty:
        print(f"No completed runs at {BASE}. Run analysis/acquisition_ablation_mini.py first.")
        return
    summary = summarize_runs(runs)
    tests = paired_tests(runs)
    runs.to_csv(RUNS_OUT, index=False)
    summary.to_csv(SUMMARY_OUT, index=False)
    tests.to_csv(TESTS_OUT, index=False)
    write_plot(summary)
    print(summary.to_string(index=False))
    print(f"\nWrote {RUNS_OUT}")
    print(f"Wrote {SUMMARY_OUT}")
    print(f"Wrote {TESTS_OUT}")
    if PLOT_SVG.exists():
        print(f"Wrote {PLOT_SVG}")
        print(f"Wrote {PLOT_HTML}")


if __name__ == "__main__":
    main()
