# MLDEx - Per-cycle inference-pool Spearman trajectories from existing performance.csv files
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""
Per-cycle inference-pool Spearman trajectories from existing performance.csv files.

Renamed from ``ndcg_trajectories.py``: legacy per-cycle NDCG is NA in the
pre-correction outputs, so plotting "NDCG trajectories" from them would be
dishonest. The inference-pool Spearman column IS populated, so we plot that and
title it accordingly. This module writes one manuscript-safe static SVG and one
self-contained Plotly HTML per dataset.

WINDOW C note: once corrected HPC runs exist with cycle_ranking_metrics.csv
(numeric NDCG), a parallel ``ndcg_trajectories_corrected.py`` can plot TRUE NDCG
trajectories from the sidecar. That is a post-HPC (WINDOW C) task, not this one;
this script deliberately never claims to plot NDCG.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

RESULTS_DIR = Path("Results/MLDE_Benchmark")
OUT_DIR = Path("Plots/phase3")
METRIC = "infer_spearman"
FALLBACK_METRIC = "test_spearman"

COLUMNS = [
    "cycle",
    "train_spearman",
    "train_pearson",
    "train_ndcg",
    "train_r2",
    "train_mse",
    "test_spearman",
    "test_pearson",
    "test_ndcg",
    "test_r2",
    "test_mse",
    "infer_spearman",
    "infer_pearson",
    "infer_ndcg",
    "infer_r2",
    "infer_mse",
]

TOP_COMBOS = {
    "GFP": [("prost_t5", "rf"), ("georgiev", "svr"), ("one_hot", "rf")],
    "PHOT": [("prost_t5", "rf"), ("georgiev", "elastic_net"), ("esmc_600m", "lightgbm")],
    "RASK": [("prost_t5", "rf"), ("esmc_600m", "lightgbm"), ("esmc_600m", "rf")],
    "YAP1": [("blosum50", "elastic_net"), ("georgiev", "svr"), ("blosum50", "svr")],
}


def load_performance_csv(run_dir: Path) -> pd.DataFrame | None:
    perf_path = run_dir / "performance.csv"
    if not perf_path.exists():
        return None
    df = pd.read_csv(perf_path, comment="#", header=None, skipinitialspace=True)
    if df.shape[1] != len(COLUMNS):
        return None
    df.columns = COLUMNS
    for column in COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def collect_trajectories(
    dataset: str,
    repr_type: str,
    model_type: str,
    metric: str = METRIC,
) -> tuple[pd.Series, pd.Series, int] | None:
    pattern = f"*{dataset}_{repr_type}_{model_type}_*"
    trajectories = []
    for run_dir in RESULTS_DIR.glob(pattern):
        df = load_performance_csv(run_dir)
        if df is None or metric not in df.columns:
            continue
        series = df.set_index("cycle")[metric].replace([np.inf, -np.inf], np.nan)
        series = series[~series.index.duplicated(keep="last")]
        if series.notna().any():
            trajectories.append(series)
    if not trajectories:
        return None
    aligned = pd.concat(trajectories, axis=1)
    return aligned.mean(axis=1, skipna=True), aligned.sem(axis=1, skipna=True), len(trajectories)


def _trajectory_for_combo(dataset: str, repr_type: str, model_type: str):
    result = collect_trajectories(dataset, repr_type, model_type, METRIC)
    if result is not None and result[0].notna().any():
        return METRIC, result
    return FALLBACK_METRIC, collect_trajectories(dataset, repr_type, model_type, FALLBACK_METRIC)


def build_figure(dataset: str) -> go.Figure | None:
    fig = go.Figure()
    for repr_type, model_type in TOP_COMBOS[dataset]:
        metric, result = _trajectory_for_combo(dataset, repr_type, model_type)
        if result is None:
            print(f"SKIP {dataset}/{repr_type}/{model_type}: no matching runs found")
            continue
        mean_traj, sem_traj, n_runs = result
        fig.add_trace(
            go.Scatter(
                x=mean_traj.index,
                y=mean_traj.values,
                error_y=dict(type="data", array=sem_traj.fillna(0).values),
                mode="lines+markers",
                name=f"{repr_type}-{model_type} (n={n_runs})",
                customdata=np.repeat(metric, len(mean_traj)),
                hovertemplate="Cycle %{x}<br>Spearman %{y:.3f}<br>%{customdata}<extra>%{fullData.name}</extra>",
            )
        )
    if not fig.data:
        return None
    fig.update_layout(
        title=f"Inference-pool Spearman trajectory: {dataset}",
        xaxis_title="Cycle",
        yaxis_title="Inference-pool Spearman (mean +/- SEM)",
        template="plotly_white",
        width=900,
        height=560,
        legend_title_text="Representation-model",
        margin=dict(l=70, r=30, t=70, b=60),
    )
    fig.update_yaxes(zeroline=True, zerolinewidth=1, zerolinecolor="#B0B0B0")
    return fig


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for dataset in TOP_COMBOS:
        fig = build_figure(dataset)
        if fig is None:
            continue
        svg_path = OUT_DIR / f"inference_spearman_trajectory_{dataset}.svg"
        html_path = OUT_DIR / f"inference_spearman_trajectory_{dataset}.html"
        fig.write_image(str(svg_path))
        fig.write_html(str(html_path), include_plotlyjs=True, full_html=True)
        print(f"Wrote {svg_path}")
        print(f"Wrote {html_path}")


if __name__ == "__main__":
    main()
