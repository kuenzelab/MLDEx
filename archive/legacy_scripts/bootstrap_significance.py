# MLDEx - Phase 3 statistical analysis for existing local benchmark results
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""
Phase 3 statistical analysis for existing local benchmark results.

Reads:
    Results/runs_results_final.csv

Writes:
    analysis/output/bootstrap_ci_clustered.csv
    analysis/output/mcnemar_table.csv
    analysis/output/completion_sensitivity.csv
    analysis/output/top_competitor_comparisons.csv

The source CSV stores one row per benchmark run with columns:
run_id, status, result, dataset, model, embedding, n_Gain, n_Start, run,
last_cycle. A paired "scenario" is dataset + n_Start + n_Gain + run.
"""

from __future__ import annotations

import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests

RESULTS_CSV = Path("Results/runs_results_final.csv")
OUT_DIR = Path("analysis/output")
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_BOOTSTRAP = 2000
RNG_SEED = 42
TOP_COMPETITORS = 5

EMB_COL = "embedding"
MODEL_COL = "model"
NSTART_COL = "n_Start"
NGAIN_COL = "n_Gain"
SCENARIO_COLS = ["dataset", NSTART_COL, NGAIN_COL, "run"]
COMBO_COLS = [EMB_COL, MODEL_COL]
REQUIRED_COLUMNS = SCENARIO_COLS + COMBO_COLS + ["result"]
TREATMENTS = ("conservative", "completed_only")


def stable_seed(base_seed: int, *parts: object) -> int:
    key = "|".join(str(part) for part in parts).encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=4).digest()
    return base_seed + int.from_bytes(digest, "big")


def bootstrap_success_ratio_ci(
    success_flags: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    seed: int = RNG_SEED,
):
    """95% CI on a binary success-rate column via percentile bootstrap."""
    rng = np.random.default_rng(seed)
    success_flags = np.asarray(success_flags, dtype=float)
    success_flags = success_flags[~np.isnan(success_flags)]
    if len(success_flags) == 0:
        return np.nan, np.nan, np.nan
    obs = success_flags.mean()
    boot_means = np.empty(n_boot)
    for i in range(n_boot):
        sample = rng.choice(success_flags, size=len(success_flags), replace=True)
        boot_means[i] = sample.mean()
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return obs, lo, hi


def cohens_h(p1: float, p2: float) -> float:
    """Effect size for difference between two proportions."""
    p1 = float(np.clip(p1, 0.0, 1.0))
    p2 = float(np.clip(p2, 0.0, 1.0))
    phi1 = 2 * np.arcsin(np.sqrt(p1))
    phi2 = 2 * np.arcsin(np.sqrt(p2))
    return phi1 - phi2


def combo_label(embedding: str, model: str) -> str:
    return f"{embedding}__{model}"


def _split_combo(label: str) -> tuple[str, str]:
    embedding, model = label.split("__", 1)
    return embedding, model


def load_raw_results(results_csv: Path = RESULTS_CSV) -> pd.DataFrame:
    df = pd.read_csv(results_csv)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise AssertionError(f"Missing expected columns {missing}. Found: {list(df.columns)}")
    df = df.copy()
    df["combo"] = df[EMB_COL].astype(str) + "__" + df[MODEL_COL].astype(str)
    return df


def apply_missing_treatment(df: pd.DataFrame, treatment: str) -> pd.DataFrame:
    """Return rows with a binary success column under the requested treatment."""
    if treatment not in TREATMENTS:
        raise ValueError(f"Unknown treatment {treatment!r}; expected one of {TREATMENTS}")
    treated = df.copy()
    if treatment == "completed_only":
        treated = treated[treated["result"].isin(["success", "failure"])].copy()
    treated["success"] = (treated["result"] == "success").astype(float)
    treated["treatment"] = treatment
    return treated


def load_finished(results_csv: Path = RESULTS_CSV) -> pd.DataFrame:
    """Backward-compatible completed-only loader used by older tests."""
    return apply_missing_treatment(load_raw_results(results_csv), "completed_only")


def build_paired_matrix(df: pd.DataFrame, scenario_cols: list[str] | None = None) -> pd.DataFrame:
    """Pivot treated results to scenario rows and combo columns."""
    scenario_cols = scenario_cols or SCENARIO_COLS
    return df.pivot_table(
        index=scenario_cols,
        columns="combo",
        values="success",
        aggfunc="first",
    )


def exact_mcnemar_p(ref_success: np.ndarray, comp_success: np.ndarray) -> tuple[int, int, float]:
    """Exact two-sided McNemar p-value for paired binary outcomes."""
    ref = np.asarray(ref_success, dtype=int)
    comp = np.asarray(comp_success, dtype=int)
    b = int(((ref == 1) & (comp == 0)).sum())
    c = int(((ref == 0) & (comp == 1)).sum())
    discordant = b + c
    if discordant == 0:
        return b, c, 1.0
    return b, c, float(binomtest(min(b, c), discordant, 0.5, alternative="two-sided").pvalue)


def mcnemar_comparisons(pivot: pd.DataFrame, treatment: str) -> pd.DataFrame:
    rows = []
    for combo_a, combo_b in combinations(sorted(pivot.columns), 2):
        paired = pivot[[combo_a, combo_b]].dropna()
        if paired.empty:
            continue
        a_values = paired[combo_a].astype(int).to_numpy()
        b_values = paired[combo_b].astype(int).to_numpy()
        b_count, c_count, p_value = exact_mcnemar_p(a_values, b_values)
        rate_a = float(a_values.mean())
        rate_b = float(b_values.mean())
        emb_a, model_a = _split_combo(combo_a)
        emb_b, model_b = _split_combo(combo_b)
        rows.append(
            {
                "treatment": treatment,
                "combo_a": combo_a,
                "embedding_a": emb_a,
                "model_a": model_a,
                "combo_b": combo_b,
                "embedding_b": emb_b,
                "model_b": model_b,
                "n_paired": len(paired),
                "success_rate_a": rate_a,
                "success_rate_b": rate_b,
                "success_rate_diff_a_minus_b": rate_a - rate_b,
                "cohens_h_a_minus_b": cohens_h(rate_a, rate_b),
                "a_success_b_failure": b_count,
                "a_failure_b_success": c_count,
                "p_value": p_value,
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_adj_holm"] = np.nan
        out["significant_at_0.05"] = False
        for treatment_name, idx in out.groupby("treatment").groups.items():
            reject, p_adj, _, _ = multipletests(out.loc[idx, "p_value"], method="holm")
            out.loc[idx, "p_adj_holm"] = p_adj
            out.loc[idx, "significant_at_0.05"] = reject
        out = out.sort_values(["treatment", "p_adj_holm", "p_value", "combo_a", "combo_b"])
    return out


def _bootstrap_group(
    group: pd.DataFrame,
    group_key: dict[str, object],
    treatment: str,
    n_boot: int,
    seed: int,
) -> list[dict[str, object]]:
    pivot = build_paired_matrix(group)
    if pivot.empty:
        return []
    rng = np.random.default_rng(seed)
    row_indices = np.arange(len(pivot))
    rows = []
    for combo in sorted(pivot.columns):
        values = pivot[combo].to_numpy(dtype=float)
        observed = values[~np.isnan(values)]
        if len(observed) == 0:
            continue
        boot = np.empty(n_boot)
        for i in range(n_boot):
            sample = values[rng.choice(row_indices, size=len(row_indices), replace=True)]
            sample = sample[~np.isnan(sample)]
            boot[i] = np.nan if len(sample) == 0 else sample.mean()
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        embedding, model = _split_combo(combo)
        rows.append(
            {
                **group_key,
                "treatment": treatment,
                "embedding": embedding,
                "model": model,
                "combo": combo,
                "n_observations": int(len(observed)),
                "n_scenario_clusters": int(len(pivot)),
                "success_rate": float(observed.mean()),
                "ci_low": float(lo),
                "ci_high": float(hi),
            }
        )
    return rows


def clustered_bootstrap_table(
    df: pd.DataFrame,
    treatment: str,
    n_boot: int = N_BOOTSTRAP,
    seed: int = RNG_SEED,
) -> pd.DataFrame:
    """Scenario-cluster bootstrap CIs for aggregate success rates."""
    rows: list[dict[str, object]] = []
    rows.extend(
        _bootstrap_group(
            df,
            {"level": "overall", "dataset": "ALL", NSTART_COL: "ALL", NGAIN_COL: "ALL"},
            treatment,
            n_boot,
            seed,
        )
    )
    for dataset, group in df.groupby("dataset"):
        rows.extend(
            _bootstrap_group(
                group,
                {"level": "dataset", "dataset": dataset, NSTART_COL: "ALL", NGAIN_COL: "ALL"},
                treatment,
                n_boot,
                stable_seed(seed, "dataset", dataset),
            )
        )
    for keys, group in df.groupby(["dataset", NSTART_COL, NGAIN_COL]):
        dataset, n_start, n_gain = keys
        rows.extend(
            _bootstrap_group(
                group,
                {
                    "level": "dataset_nstart_ngain",
                    "dataset": dataset,
                    NSTART_COL: n_start,
                    NGAIN_COL: n_gain,
                },
                treatment,
                n_boot,
                stable_seed(seed, *keys),
            )
        )
    return pd.DataFrame(rows)


def completion_sensitivity_table(raw_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["dataset", NSTART_COL, NGAIN_COL, EMB_COL, MODEL_COL, "combo"]
    for keys, group in raw_df.groupby(group_cols):
        counts = group["result"].value_counts(dropna=False)
        completed = group[group["result"].isin(["success", "failure"])]
        conservative_rate = float((group["result"] == "success").mean()) if len(group) else np.nan
        completed_rate = (
            float((completed["result"] == "success").mean()) if len(completed) else np.nan
        )
        rows.append(
            {
                **dict(zip(group_cols, keys)),
                "total_runs": int(len(group)),
                "completed_runs": int(len(completed)),
                "success_runs": int(counts.get("success", 0)),
                "failure_runs": int(counts.get("failure", 0)),
                "open_runs": int(counts.get("open", 0)),
                "error_runs": int(counts.get("error", 0)),
                "other_nonterminal_runs": int(
                    len(group)
                    - counts.get("success", 0)
                    - counts.get("failure", 0)
                    - counts.get("open", 0)
                    - counts.get("error", 0)
                ),
                "conservative_success_rate": conservative_rate,
                "completed_only_success_rate": completed_rate,
                "completed_minus_conservative": completed_rate - conservative_rate
                if not np.isnan(completed_rate)
                else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["dataset", NSTART_COL, NGAIN_COL, "conservative_success_rate"],
        ascending=[True, True, True, False],
    )


def _top_competitors_for_group(
    group: pd.DataFrame,
    treatment: str,
    group_key: tuple[object, object, object],
) -> list[dict[str, object]]:
    dataset, n_start, n_gain = group_key
    rates = (
        group.groupby("combo")["success"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "success_rate", "count": "n_runs"})
        .sort_values(["success_rate", "n_runs"], ascending=[False, False])
    )
    if len(rates) < 2:
        return []

    top_combo = rates.index[0]
    competitor_combos = list(rates.index[1 : TOP_COMPETITORS + 1])
    pivot = build_paired_matrix(group)
    rows = []
    for rank, competitor in enumerate(competitor_combos, start=2):
        paired = pivot[[top_combo, competitor]].dropna()
        if paired.empty:
            continue
        top_values = paired[top_combo].astype(int).to_numpy()
        comp_values = paired[competitor].astype(int).to_numpy()
        b_count, c_count, p_value = exact_mcnemar_p(top_values, comp_values)
        top_embedding, top_model = _split_combo(top_combo)
        comp_embedding, comp_model = _split_combo(competitor)
        top_rate = float(top_values.mean())
        comp_rate = float(comp_values.mean())
        rows.append(
            {
                "treatment": treatment,
                "dataset": dataset,
                NSTART_COL: n_start,
                NGAIN_COL: n_gain,
                "top_combo": top_combo,
                "top_embedding": top_embedding,
                "top_model": top_model,
                "competitor_combo": competitor,
                "competitor_embedding": comp_embedding,
                "competitor_model": comp_model,
                "competitor_rank": rank,
                "n_paired": int(len(paired)),
                "top_success_rate": top_rate,
                "competitor_success_rate": comp_rate,
                "absolute_success_rate_diff": top_rate - comp_rate,
                "cohens_h": cohens_h(top_rate, comp_rate),
                "top_success_competitor_failure": b_count,
                "top_failure_competitor_success": c_count,
                "p_value": p_value,
            }
        )
    return rows


def top_competitor_comparisons(df: pd.DataFrame, treatment: str) -> pd.DataFrame:
    rows = []
    for group_key, group in df.groupby(["dataset", NSTART_COL, NGAIN_COL]):
        rows.extend(_top_competitors_for_group(group, treatment, group_key))
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_adj_holm"] = np.nan
        out["significant_at_0.05"] = False
        for treatment_name, idx in out.groupby("treatment").groups.items():
            reject, p_adj, _, _ = multipletests(out.loc[idx, "p_value"], method="holm")
            out.loc[idx, "p_adj_holm"] = p_adj
            out.loc[idx, "significant_at_0.05"] = reject
        out = out.sort_values(
            ["treatment", "dataset", NSTART_COL, NGAIN_COL, "competitor_rank"]
        )
    return out


def main() -> None:
    raw = load_raw_results()

    bootstrap_tables = []
    mcnemar_tables = []
    top_tables = []
    for treatment in TREATMENTS:
        treated = apply_missing_treatment(raw, treatment)
        bootstrap_tables.append(clustered_bootstrap_table(treated, treatment))
        mcnemar_tables.append(mcnemar_comparisons(build_paired_matrix(treated), treatment))
        top_tables.append(top_competitor_comparisons(treated, treatment))

    bootstrap_df = pd.concat(bootstrap_tables, ignore_index=True)
    mcnemar_df = pd.concat(mcnemar_tables, ignore_index=True)
    sensitivity_df = completion_sensitivity_table(raw)
    top_df = pd.concat(top_tables, ignore_index=True)

    bootstrap_path = OUT_DIR / "bootstrap_ci_clustered.csv"
    mcnemar_path = OUT_DIR / "mcnemar_table.csv"
    sensitivity_path = OUT_DIR / "completion_sensitivity.csv"
    top_path = OUT_DIR / "top_competitor_comparisons.csv"

    bootstrap_df.to_csv(bootstrap_path, index=False)
    mcnemar_df.to_csv(mcnemar_path, index=False)
    sensitivity_df.to_csv(sensitivity_path, index=False)
    top_df.to_csv(top_path, index=False)

    print(f"Wrote {len(bootstrap_df)} clustered bootstrap rows -> {bootstrap_path}")
    print(f"Wrote {len(mcnemar_df)} exact McNemar rows -> {mcnemar_path}")
    print(f"Wrote {len(sensitivity_df)} completion sensitivity rows -> {sensitivity_path}")
    print(f"Wrote {len(top_df)} top-competitor rows -> {top_path}")


if __name__ == "__main__":
    main()
