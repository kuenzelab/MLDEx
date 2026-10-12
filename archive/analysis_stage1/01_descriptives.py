#!/usr/bin/env python3
# MLDEx - Stage 1 - descriptive tables
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Stage 1 - descriptive tables.

Every number that appears in the manuscript as a rate, count, median or cost is written
here to results/tables/*.csv. Nothing is computed inline in a figure script.

Populations (see DECISIONS.md D6):
  * "all"    - all three acquisition policies; primary for the headline model
  * "greedy" - greedy only; primary for the representation x regressor leaderboard
Each table carries a `population` column so a reader can never mistake one for the other.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

T = S.TABLES
FACTORS = ["dataset", "embedding", "model", "n_start", "n_gain", "acquisition", "seed"]


def rate_table(df: pd.DataFrame, by: list[str], population: str) -> pd.DataFrame:
    """Success ratio + Wilson interval + cycles-to-success, grouped by `by`."""
    g = df.groupby(by, observed=True)
    out = g.agg(
        n_runs=("success", "size"),
        n_success=("success", "sum"),
        mean_wall_s=("wall_s", "mean"),
        total_wall_s=("wall_s", "sum"),
    ).reset_index()
    out["success_ratio"] = out["n_success"] / out["n_runs"]
    lo, hi = S.wilson_ci(out["n_success"], out["n_runs"])
    out["wilson_lo"], out["wilson_hi"] = lo, hi

    won = df[df["success"] == 1]
    if len(won):
        c = won.groupby(by, observed=True)["n_cycles_completed"].agg(
            cycles_to_success_median="median",
            cycles_to_success_q1=lambda s: s.quantile(0.25),
            cycles_to_success_q3=lambda s: s.quantile(0.75),
            cycles_to_success_mean="mean",
        ).reset_index()
        out = out.merge(c, on=by, how="left")
    out["population"] = population
    return out


def save(df: pd.DataFrame, name: str, si: bool = False) -> pd.DataFrame:
    df.to_csv(T / name, index=False)
    if si:
        df.to_csv(S.TAB_SI / name, index=False)
    print(f"  wrote results/tables/{name:<52} {len(df):>7,} rows")
    return df


def marginals(runs: pd.DataFrame) -> None:
    print("\n[1] marginal success ratios")
    parts = []
    for pop, df in (("all", runs), ("greedy", runs[runs["acquisition"] == "greedy"])):
        for f in FACTORS:
            t = rate_table(df, [f], pop).rename(columns={f: "level"})
            t.insert(0, "factor", f)
            parts.append(t)
    save(pd.concat(parts, ignore_index=True), "success_marginals.csv")


def by_library(runs: pd.DataFrame) -> None:
    print("\n[2] library x design factor")
    for f in ["acquisition", "n_gain", "n_start", "model", "embedding"]:
        save(rate_table(runs, ["dataset", f], "all"), f"success_dataset_x_{f}.csv", si=True)
    save(rate_table(runs, ["dataset", "acquisition", "n_gain"], "all"),
         "success_dataset_acquisition_ngain.csv")
    save(rate_table(runs, ["dataset", "acquisition", "n_start"], "all"),
         "success_dataset_acquisition_nstart.csv", si=True)


def combinations(runs: pd.DataFrame) -> None:
    print("\n[3] representation x regressor combinations")
    greedy = runs[runs["acquisition"] == "greedy"]
    save(rate_table(greedy, ["embedding", "model"], "greedy"),
         "combo_success_greedy.csv")
    save(rate_table(greedy, ["dataset", "embedding", "model"], "greedy"),
         "combo_success_greedy_by_dataset.csv", si=True)
    save(rate_table(runs, ["embedding", "model"], "all"),
         "combo_success_all_acquisitions.csv", si=True)


def nstart_effect(runs: pd.DataFrame) -> None:
    """nStart effect within the balanced block (all four libraries at every level)."""
    print("\n[4] initial set size, balanced block")
    greedy = runs[runs["acquisition"] == "greedy"]
    save(rate_table(greedy, ["n_start"], "greedy"), "nstart_effect_balanced.csv")
    save(rate_table(greedy, ["dataset", "n_start"], "greedy"),
         "nstart_effect_balanced_by_dataset.csv", si=True)


def failure_anatomy(runs: pd.DataFrame) -> None:
    """failure_anatomy.
    
    Notes:
        - how far did failures get? plateau runs stop early; timeouts run out of wall
          clock
    """
    print("\n[5] failure anatomy")
    t = (runs.groupby(["dataset", "acquisition", "final_status"], observed=True)
             .size().rename("n_runs").reset_index())
    t["frac_of_cell"] = t["n_runs"] / t.groupby(["dataset", "acquisition"],
                                                observed=True)["n_runs"].transform("sum")
    save(t, "failure_status_by_dataset_acquisition.csv", si=True)

    fail = runs[runs["success"] == 0].copy()
    fail["shortfall"] = fail["target"] - fail["best_final"]
    fail["rel_shortfall"] = fail["shortfall"] / fail["target"]
    t2 = (fail.groupby(["dataset", "final_status"], observed=True)
              .agg(n_runs=("success", "size"),
                   median_cycles=("n_cycles_completed", "median"),
                   median_best_final=("best_final", "median"),
                   median_shortfall=("shortfall", "median"),
                   median_rel_shortfall=("rel_shortfall", "median"),
                   median_wall_s=("wall_s", "median")).reset_index())
    save(t2, "failure_depth_by_dataset_status.csv", si=True)


def cost(runs: pd.DataFrame) -> None:
    print("\n[6] compute cost")
    greedy = runs[runs["acquisition"] == "greedy"]
    for key, name in (("embedding", "cost_by_embedding.csv"), ("model", "cost_by_model.csv")):
        t = rate_table(greedy, [key], "greedy")
        t["cpu_hours_total"] = t["total_wall_s"] / 3600.0
        t["cpu_hours_per_run"] = t["mean_wall_s"] / 3600.0
        t["successes_per_cpu_hour"] = t["n_success"] / t["cpu_hours_total"]
        save(t, name)
    t = rate_table(greedy, ["embedding", "model"], "greedy")
    t["cpu_hours_total"] = t["total_wall_s"] / 3600.0
    t["cpu_hours_per_run"] = t["mean_wall_s"] / 3600.0
    t["successes_per_cpu_hour"] = t["n_success"] / t["cpu_hours_total"]
    save(t, "cost_by_combination_greedy.csv", si=True)


def ranking_metrics(cycles: pd.DataFrame, runs: pd.DataFrame) -> None:
    """ranking_metrics.
    
    Notes:
        - trajectories: median +- IQR per cycle, per dataset and acquisition
        - does cycle-1 ranking quality predict eventual success? (SI calibration panel)
    """
    print("\n[7] surrogate ranking quality")
    keys = ["run_id", "embedding", "model", "dataset", "acquisition", "cycle",
            "ndcg_at_10", "ndcg_at_50", "top_10_recall", "pool_spearman",
            "normalized_regret", "best_known_after"]
    c = cycles[keys]
    g = c[c["acquisition"] == "greedy"]

    t = (g.groupby(["embedding"], observed=True)
           .agg(n_cycle_rows=("cycle", "size"),
                ndcg_at_10=("ndcg_at_10", "mean"),
                ndcg_at_50=("ndcg_at_50", "mean"),
                top_10_recall=("top_10_recall", "mean"),
                pool_spearman=("pool_spearman", "mean")).reset_index())
    t["population"] = "greedy"
    save(t, "ranking_metrics_by_embedding.csv")

    t = (g.groupby(["model"], observed=True)
           .agg(n_cycle_rows=("cycle", "size"),
                ndcg_at_10=("ndcg_at_10", "mean"),
                ndcg_at_50=("ndcg_at_50", "mean"),
                top_10_recall=("top_10_recall", "mean"),
                pool_spearman=("pool_spearman", "mean")).reset_index())
    t["population"] = "greedy"
    save(t, "ranking_metrics_by_model.csv")

    traj = (c.groupby(["dataset", "acquisition", "cycle"], observed=True)
              .agg(n=("run_id", "size"),
                   regret_median=("normalized_regret", "median"),
                   regret_q1=("normalized_regret", lambda s: s.quantile(0.25)),
                   regret_q3=("normalized_regret", lambda s: s.quantile(0.75)),
                   best_median=("best_known_after", "median"),
                   ndcg10_median=("ndcg_at_10", "median"),
                   spearman_median=("pool_spearman", "median")).reset_index())
    save(traj, "trajectories_by_dataset_acquisition.csv", si=True)

    c1 = c[c["cycle"] == 1][["run_id", "ndcg_at_10", "ndcg_at_50",
                             "top_10_recall", "pool_spearman"]]
    m = runs[["run_id", "success", "dataset", "acquisition"]].merge(c1, on="run_id")
    rows = []
    for metric in ["ndcg_at_10", "ndcg_at_50", "top_10_recall", "pool_spearman"]:
        sub = m.dropna(subset=[metric])
        for ds, d in list(sub.groupby("dataset", observed=True)) + [("all", sub)]:
            if d[metric].std() == 0 or len(d) < 10:
                continue
            from scipy import stats as sps
            rho, p = sps.spearmanr(d[metric], d["success"])
            rows.append({"dataset": ds, "metric": metric, "n_runs": len(d),
                         "spearman_vs_success": rho, "p_value": p,
                         "mean_metric_success": d.loc[d.success == 1, metric].mean(),
                         "mean_metric_failure": d.loc[d.success == 0, metric].mean()})
    save(pd.DataFrame(rows), "cycle1_metric_predicts_success.csv", si=True)


def library_properties() -> pd.DataFrame:
    """Carry-over 9: library composition, fitness distribution and the DDG relationship.

    Recomputed here from Data/Protein_Gym_Datasets/*.csv rather than copied from the old
    paper. The unfiltered library is the primary view; the delta_excl = 0.5 filter that
    the campaign applied is evaluated against it.
    """
    print("\n[8] library properties and DDG (recomputed from the DMS tables)")
    from scipy import stats as sps
    rows, dist_rows, top_rows = [], [], []
    for ds in S.DATASETS:
        p = S.ROOT / "Data" / "Protein_Gym_Datasets" / f"{ds}.csv"
        if not p.exists():
            print(f"  !! missing {p}")
            continue
        d = pd.read_csv(p)
        ddg_col = [c for c in d.columns if "G" in c and ("Δ" in c or "dd" in c.lower())]
        ddg_col = ddg_col[0] if ddg_col else None
        y = pd.to_numeric(d["Norm_Score_1"], errors="coerce")
        keep = pd.to_numeric(d[ddg_col], errors="coerce") <= 0.5 if ddg_col else None

        n_mut = d["mutant"].astype(str).str.count(":") + 1 if "mutant" in d else None
        row = {"dataset": ds, "n_variants_raw": len(d),
               "n_variants_filtered": int(keep.sum()) if keep is not None else np.nan,
               "expected_library_size": S.LIBRARY_SIZE[ds],
               "score_min": y.min(), "score_median": y.median(), "score_max": y.max(),
               "score_mean": y.mean(), "score_std": y.std(),
               "seq_len": int(len(str(d["mutated_sequence"].iloc[0])))
               if "mutated_sequence" in d else np.nan,
               "n_at_or_above_target": int((y >= 0.95 * y.max()).sum()),
               "frac_at_or_above_target": float((y >= 0.95 * y.max()).mean()),
               "max_mutations_per_variant": int(n_mut.max()) if n_mut is not None else np.nan,
               "median_mutations_per_variant": float(n_mut.median())
               if n_mut is not None else np.nan}
        if ddg_col is not None:
            g = pd.to_numeric(d[ddg_col], errors="coerce")
            ok = g.notna() & y.notna()
            rho, prho = sps.spearmanr(g[ok], y[ok])
            r, pr = sps.pearsonr(g[ok], y[ok])
            tgt = y >= 0.95 * y.max()
            row.update({
                "ddg_spearman_vs_fitness": rho, "ddg_spearman_p": prho,
                "ddg_pearson_vs_fitness": r, "ddg_pearson_p": pr,
                "ddg_median": float(g.median()),
                "n_excluded_by_filter": int((~keep).sum()),
                "frac_excluded_by_filter": float((~keep).mean()),
                "n_target_variants_total": int(tgt.sum()),
                "n_target_variants_removed_by_filter": int((tgt & ~keep).sum()),
                "median_score_included": float(y[keep].median()),
                "median_score_excluded": float(y[~keep].median()),
            })
        rows.append(row)

        hist, edges = np.histogram(y.dropna(), bins=50, range=(0, 1))
        for h, e0, e1 in zip(hist, edges[:-1], edges[1:]):
            dist_rows.append({"dataset": ds, "bin_lo": e0, "bin_hi": e1, "count": int(h),
                              "frac": h / len(y.dropna())})
        for q in [0.90, 0.95, 0.99]:
            thr = q * y.max()
            top_rows.append({"dataset": ds, "quantile_of_max": q, "threshold": thr,
                             "n_variants": int((y >= thr).sum()),
                             "n_removed_by_ddg_filter":
                                 int(((y >= thr) & ~keep).sum()) if keep is not None else np.nan})

    tab = pd.DataFrame(rows)
    save(tab, "library_properties.csv")
    save(pd.DataFrame(dist_rows), "library_score_distribution.csv", si=True)
    save(pd.DataFrame(top_rows), "ddg_filter_top_variant_sensitivity.csv", si=True)
    return tab


def embedding_dimensions() -> None:
    """Feature dimensionality per representation, with an explicit provenance column.

    Only three sources are trusted: a cached feature matrix on disk (`cache`), a local
    model config (`config`), or the deterministic per-residue rule k x L validated
    against the cache (`rule (validated)`). Encoders whose weights live only on the HPC
    are left blank with source `unavailable`, never guessed. See DECISIONS.md D7.
    
    Notes:
        - per-residue encoders: dim = k x L, k inferred from a cached matrix
    """
    print("\n[9] embedding dimensionality")
    import json

    lens: dict[str, int] = {}
    for ds in S.DATASETS:
        p = S.ROOT / "Data" / "Protein_Gym_Datasets" / f"{ds}.csv"
        if p.exists():
            d = pd.read_csv(p, usecols=["mutated_sequence"], nrows=1)
            lens[ds] = len(str(d["mutated_sequence"].iloc[0]))

    measured: dict[tuple[str, str], int] = {}
    alias = {"site_georgiev": "site:georgiev", "delta_georgiev": "delta:georgiev"}
    for f in sorted((S.ROOT / "mldex" / "cache").glob("*.npz")):
        ds, _, emb = f.stem.partition("__")
        emb = alias.get(emb, emb)
        try:
            with np.load(f, allow_pickle=True) as z:
                measured[(ds, emb)] = int(z["X"].shape[1])
        except Exception:
            continue

    per_res_k: dict[str, int] = {}
    for (ds, emb), dim in measured.items():
        if ds in lens and dim % lens[ds] == 0 and emb in {
                "one_hot", "georgiev", "kidera", "physchem",
                "blosum45", "blosum50", "blosum62", "blosum80", "blosum90"}:
            per_res_k.setdefault(emb, dim // lens[ds])

    rows = []
    for emb in S.EMBEDDINGS:
        for ds in S.DATASETS:
            dim, src = np.nan, "unavailable"
            if (ds, emb) in measured:
                dim, src = measured[(ds, emb)], "cache"
            elif emb in per_res_k and ds in lens:
                dim, src = per_res_k[emb] * lens[ds], "rule k x L (validated on cache)"
            elif emb in {"site:georgiev", "delta:georgiev"} and "georgiev" in per_res_k:
                dim, src = per_res_k["georgiev"], "rule (single mutated position)"
            else:
                cfgs = list((S.ROOT.parent / ".hf_cache").rglob("config.json")) \
                    if (S.ROOT.parent / ".hf_cache").exists() else []
                for c in cfgs:
                    tag = emb.split(":")[-1].lower().replace("_", "")
                    if tag[:5] in str(c).lower().replace("-", "").replace("_", ""):
                        try:
                            j = json.loads(c.read_text())
                            h = j.get("hidden_size") or j.get("d_model")
                            if h:
                                dim, src = int(h), f"config ({c.parent.name[:12]})"
                        except Exception:
                            pass
                        break
            rows.append({"embedding": emb, "family": S.EMB_FAMILY[emb], "dataset": ds,
                         "seq_len": lens.get(ds, np.nan), "n_features": dim, "source": src})
    t = pd.DataFrame(rows)
    save(t, "embedding_dimensions.csv", si=True)
    n_known = int(t["n_features"].notna().sum())
    print(f"  dimensionality resolved for {n_known}/{len(t)} representation x library pairs")


def esm1v_zeroshot() -> None:
    """Carry-over 9: the ESM-1v zero-shot baseline, recomputed from the cached
    position log-probabilities (masked-marginal scoring).

    score(variant) = sum over its substitutions of  log P(mut aa | position)
                                                  - log P(wt  aa | position)

    The cache covers GFP, PHOT and RASK. YAP1 was never cached and the ESM-1v weights
    are not available on this machine, so YAP1 is reported as not computed rather than
    filled in from anywhere else.
    """
    print("\n[10] ESM-1v zero-shot baseline (from cached position log-probs)")
    from scipy import stats as sps
    cache = S.ROOT / "analysis" / "cache" / "esm1v"
    rows = []
    for ds in S.DATASETS:
        cp = cache / f"{ds}_position_log_probs.pt"
        dp = S.ROOT / "Data" / "Protein_Gym_Datasets" / f"{ds}.csv"
        if not cp.exists() or not dp.exists():
            rows.append({"dataset": ds, "status": "not computed: no cached log-probs",
                         "n_scored": 0})
            continue
        import torch
        blob = torch.load(cp, map_location="cpu", weights_only=False)
        lp, wt, aa = blob["logprobs"], blob["wt_sequence"], blob["aa_order"]
        aidx = {a: i for i, a in enumerate(aa)}

        d = pd.read_csv(dp, usecols=["mutant", "Norm_Score_1"])
        scores, keep = [], []
        for mid in d["mutant"].astype(str):
            tot, ok = 0.0, True
            for tok in mid.split(":"):
                tok = tok.strip()
                if len(tok) < 3:
                    ok = False
                    break
                w, m = tok[0], tok[-1]
                try:
                    pos = int(tok[1:-1])
                except ValueError:
                    ok = False
                    break
                if pos not in lp or m not in aidx or w not in aidx:
                    ok = False
                    break
                if wt[pos - 1] != w:
                    ok = False
                    break
                tot += float(lp[pos][aidx[m]]) - float(lp[pos][aidx[w]])
            scores.append(tot if ok else np.nan)
            keep.append(ok)
        d["esm1v"] = scores
        m = d.dropna(subset=["esm1v", "Norm_Score_1"])
        rho, prho = sps.spearmanr(m["esm1v"], m["Norm_Score_1"])
        r, pr = sps.pearsonr(m["esm1v"], m["Norm_Score_1"])
        thr = 0.95 * m["Norm_Score_1"].max()
        top = m["Norm_Score_1"] >= thr
        k = max(int(0.01 * len(m)), 1)
        picked = m.nlargest(k, "esm1v")
        rows.append({
            "dataset": ds, "status": "computed", "n_scored": int(len(m)),
            "n_unscorable": int(len(d) - len(m)),
            "spearman": rho, "spearman_p": prho, "pearson": r, "pearson_p": pr,
            "n_target_variants": int(top.sum()),
            "top1pct_k": k,
            "top1pct_recall_of_target": float(
                (picked["Norm_Score_1"] >= thr).sum() / max(int(top.sum()), 1)),
            "top1pct_max_score_found": float(picked["Norm_Score_1"].max()),
            "library_max_score": float(m["Norm_Score_1"].max()),
            "method": "ESM-1v masked-marginal, cached position log-probabilities",
        })
        print(f"  {ds:<6} spearman={rho:+.3f}  n={len(m):,}")
    for r in rows:
        if r.get("status") != "computed":
            print(f"  {r['dataset']:<6} {r['status']}")
    save(pd.DataFrame(rows), "esm1v_zeroshot_baseline.csv", si=True)


def headline_numbers(runs: pd.DataFrame) -> None:
    """headline_numbers.
    
    Notes:
        - overall success on the analysis block. v2 quoted 38.5 %, which is the FULL-set
    """
    print("\n[10] numbers.json")
    greedy = runs[runs["acquisition"] == "greedy"]
    combo = rate_table(greedy, ["embedding", "model"], "greedy").sort_values(
        "success_ratio", ascending=False)
    best = combo.iloc[0]
    upd = {
        "n_runs": int(len(runs)),
        "success_ratio_all_acquisitions": float(runs["success"].mean()),
        "n_runs_designed": int(len(S.DATASETS) * len(S.EMBEDDINGS) * len(S.MODELS)
                               * len(S.N_START_PRIMARY) * len(S.N_GAIN)
                               * len(S.ACQUISITIONS) * len(S.SEEDS)),
        "n_cycle_rows": int(S.load_cycles(columns=["cycle"]).shape[0]),
        "n_combinations": int(len(S.EMBEDDINGS) * len(S.MODELS)),
        "n_representations": len(S.EMBEDDINGS),
        "n_regressors": len(S.MODELS),
        "n_libraries": len(S.DATASETS),
        "best_combo_embedding": str(best["embedding"]),
        "best_combo_model": str(best["model"]),
        "best_combo_success": float(best["success_ratio"]),
        "best_combo_wilson_lo": float(best["wilson_lo"]),
        "best_combo_wilson_hi": float(best["wilson_hi"]),
        "best_combo_n_runs": int(best["n_runs"]),
        "worst_combo_success": float(combo.iloc[-1]["success_ratio"]),
        "worst_combo_label": f"{combo.iloc[-1]['embedding']} x {combo.iloc[-1]['model']}",
        "median_combo_success_greedy": float(combo["success_ratio"].median()),
        "combo_success_spread_pp": float(
            100 * (combo["success_ratio"].max() - combo["success_ratio"].min())),
        "total_cpu_hours": float(runs["wall_s"].sum() / 3600.0),
        "median_wall_s_per_run": float(runs["wall_s"].median()),
    }
    for ds in S.DATASETS:
        upd[f"success_{ds}"] = float(runs.loc[runs.dataset == ds, "success"].mean())
        upd[f"library_size_{ds}"] = int(S.LIBRARY_SIZE[ds])
    for acq in S.ACQUISITIONS:
        upd[f"success_{acq}"] = float(runs.loc[runs.acquisition == acq, "success"].mean())
        upd[f"success_PHOT_{acq}"] = float(
            runs.loc[(runs.dataset == "PHOT") & (runs.acquisition == acq), "success"].mean())
    for g in S.N_GAIN:
        upd[f"success_greedy_ngain{g}"] = float(greedy.loc[greedy.n_gain == g, "success"].mean())
    for n in S.N_START_PRIMARY:
        upd[f"success_greedy_nstart{n}"] = float(greedy.loc[greedy.n_start == n, "success"].mean())
    for s in S.SEEDS:
        upd[f"success_greedy_seed{s}"] = float(greedy.loc[greedy.seed == s, "success"].mean())
    S.write_numbers(population="block", update=upd)
    print(f"  {len(upd)} keys written")


def main() -> int:
    runs = S.load_runs()
    cycles = S.load_cycles()
    print("=" * 88)
    print(f"STAGE 1 - DESCRIPTIVES   {len(runs):,} runs, {len(cycles):,} cycle rows")
    print("=" * 88)
    marginals(runs)
    by_library(runs)
    combinations(runs)
    nstart_effect(runs)
    failure_anatomy(runs)
    cost(runs)
    ranking_metrics(cycles, runs)
    library_properties()
    embedding_dimensions()
    esm1v_zeroshot()
    headline_numbers(runs)
    print("\ndone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
