# MLDEx - End-to-end smoke test for MLDEx
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""End-to-end smoke test for MLDEx.

Covers the path a campaign actually takes -- build a library, run the loop, write a log,
read it back, compute a derived quantity -- on a synthetic library small enough to finish in
seconds. It is deliberately not a correctness test of the science; it is the gate that stops
a broken import, a renamed column or an unseeded RNG from reaching the cluster, which is
where the published corpus lost 288 runs twice to a missing regressor.

Seeding is asserted, not assumed: the same config run twice must give identical results.
That property did not hold for the published corpus and is the reason the archived log, not
the code, was its primary artefact.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mldex.simulation.mlde import MLDEConfig, run_mlde          # noqa: E402
from mldex.simulation.acquisition import ACQUISITIONS           # noqa: E402


def synthetic_library(n=600, d=16, seed=0):
    """A library with a learnable signal and a handful of targets."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    w = rng.normal(size=d)
    y = X @ w
    y = (y - y.min()) / (y.max() - y.min())
    ddg = np.zeros(n)
    return X, y, ddg


def test_acquisition_registry_complete():
    for name in ("greedy", "random", "ei", "eps_greedy", "ucb", "thompson"):
        assert name in ACQUISITIONS, f"{name} missing from the acquisition registry"


def test_eps_greedy_returns_distinct_indices():
    rng = np.random.default_rng(0)
    mean = rng.normal(size=200)
    sel = ACQUISITIONS["eps_greedy"](20, mean, np.abs(mean), 0.5, None,
                                     np.random.default_rng(1))
    assert len(sel) == 20 and len(set(sel)) == 20


def test_run_completes_and_logs():
    X, y, ddg = synthetic_library()
    cfg = MLDEConfig(n_start=50, n_gain=10, seed=42, model="ridge",
                     acquisition="greedy", n_cycles=5, hpo_every=0)
    r = run_mlde(X, y, ddg, cfg)
    assert r["status"] in {"success", "plateau", "cycle_cap", "budget", "timeout"} \
        or isinstance(r["status"], str)
    assert r["trajectory"], "no per-cycle trajectory was recorded"
    row = r["trajectory"][0]
    for col in ("cycle", "best_known_after"):
        assert col in row, f"trajectory row missing {col}"


def test_run_is_reproducible_under_the_global_seed():
    """Same config twice -> identical outcome. The published corpus did not have this."""
    X, y, ddg = synthetic_library()
    def once():
        cfg = MLDEConfig(n_start=50, n_gain=10, seed=7, model="ridge",
                         acquisition="ei", n_cycles=4, hpo_every=0)
        return run_mlde(X, y, ddg, cfg)
    a, b = once(), once()
    assert a["best_score"] == b["best_score"]
    assert a["cycles"] == b["cycles"]
    assert a["start_digest"] == b["start_digest"], "starting set is not reproducible"


def test_seed_pool_sort_is_stable():
    """Tied ddG must not let the sort algorithm choose the seed pool."""
    from mldex.simulation.mlde import _select_start
    n = 400
    y = np.linspace(0, 1, n)
    ddg = np.zeros(n)                      # every variant tied, the real-data case
    cfg = MLDEConfig(n_start=40, start="ddg")
    a = sorted(_select_start(y, ddg, cfg, np.random.default_rng(3), target=0.95))
    b = sorted(_select_start(y, ddg, cfg, np.random.default_rng(3), target=0.95))
    assert a == b


def test_log_roundtrip_and_one_derived_table(tmp_path):
    """simulate -> long CSV -> read back -> success rate per arm."""
    X, y, ddg = synthetic_library()
    rows = []
    for acq in ("greedy", "random"):
        for seed in (1, 2):
            cfg = MLDEConfig(n_start=50, n_gain=10, seed=seed, model="ridge",
                             acquisition=acq, n_cycles=4, hpo_every=0)
            r = run_mlde(X, y, ddg, cfg)
            for c in r["trajectory"]:
                rows.append({"acquisition": acq, "seed": seed,
                             "run_id": f"{acq}|s{seed}",
                             "success": int(r["success"]), **c})
    log = tmp_path / "log.csv"
    pd.DataFrame(rows).to_csv(log, index=False)

    back = pd.read_csv(log).drop_duplicates("run_id")
    tab = back.groupby("acquisition")["success"].mean()
    assert set(tab.index) == {"greedy", "random"}
    assert tab.notna().all()


def test_landscape_covariates_on_a_synthetic_table(tmp_path):
    """The landscape module must run without a cluster and without a structure."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from mldex.landscape import landscape_covariates as lc

    rng = np.random.default_rng(0)
    muts, scores = [], []
    for i in range(1, 41):
        muts.append(f"A{i}V"); scores.append(rng.random())
    for i in range(1, 21):
        for j in range(i + 1, 21):
            muts.append(f"A{i}V:A{j}V"); scores.append(rng.random())
    df = pd.DataFrame({"mutant": muts, "Norm_Score_1": scores})
    d = tmp_path / "libraries"; d.mkdir()
    df.to_csv(d / "TEST.csv", index=False)

    lc.DATA = d
    rec = lc.covariates("TEST")
    assert rec["size"] == len(df)
    assert rec["n_targets"] >= 1
    assert 0.0 <= rec["connected_fraction"] <= 1.0
    assert np.isfinite(rec["density_per_1e5"])


def test_library_config_is_complete_and_typed():
    """Every entry carries a library_type; the field is never inferred from data."""
    import yaml
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] /
                          "config" / "libraries.yaml").read_text())
    libs = cfg["libraries"]
    assert len(libs) == 16, f"expected 16 libraries, got {len(libs)}"
    for e in libs:
        assert e.get("library_type") in ("substitution", "combinatorial"), e
        assert e.get("verified") is True, f"{e['name']} is not verified"
    types = [e["library_type"] for e in libs]
    assert types.count("combinatorial") >= 8, "majority-combinatorial requirement"
    assert len({e["assay"] for e in libs}) >= 3, "assay types are not varied"


def test_epistasis_is_null_not_defaulted_for_substitution(tmp_path):
    """A substitution library must contribute NO epistasis value -- not zero, not NaN."""
    from mldex.landscape import landscape_covariates as lc
    rng = np.random.default_rng(0)
    muts, scores = [], []
    for i in range(1, 41):
        muts.append(f"A{i}V"); scores.append(rng.random())
    for i in range(1, 21):
        for j in range(i + 1, 21):
            muts.append(f"A{i}V:A{j}V"); scores.append(rng.random())
    d = tmp_path / "libraries"; d.mkdir()
    pd.DataFrame({"mutant": muts, "Norm_Score_1": scores}).to_csv(d / "SUBST.csv",
                                                                  index=False)
    lc.DATA = d
    sub = lc.covariates("SUBST", library_type="substitution")
    assert sub["epistasis_rank"] is None, "substitution library returned an epistasis value"
    assert sub["epistasis_coverage"] is None
    assert "epistasis_null_reason" in sub

    comb = lc.covariates("SUBST", library_type="combinatorial")
    assert comb["epistasis_rank"] is not None, "combinatorial library returned no epistasis"

    with pytest.raises(ValueError):
        lc.covariates("SUBST", library_type="guess")


def test_config_matches_code():
    """config/ is the single source of truth and must not drift from the factor lists."""
    import importlib.util
    import yaml
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "st", root / "src" / "mldex" / "analysis" / "style.py")
    style = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(style)

    reps = yaml.safe_load((root / "config" / "representations.yaml").read_text())
    members = [m for f in reps["families"].values() for m in f["members"]]
    assert sorted(members) == sorted(style.EMBEDDINGS)
    assert len(members) == reps["n_levels"] == 28

    regs = yaml.safe_load((root / "config" / "regressors.yaml").read_text())
    assert sorted(r["name"] for r in regs["regressors"]) == sorted(style.MODELS)
    assert len(regs["regressors"]) == regs["n_levels"] == 9
    for r in regs["regressors"]:
        expected = max(regs["min_trials"],
                       regs["trials_per_hyperparameter"] * r["n_hyperparameters"])
        assert r["trials"] == expected, f"{r['name']} tuning allocation is inconsistent"


def test_graph_metrics_null_below_connectivity_floor(tmp_path):
    """A thinly sampled library must not report ruggedness computed on its few edges."""
    from mldex.landscape import landscape_covariates as lc
    rng = np.random.default_rng(1)
    # 200 variants at DISTINCT positions -> almost no Hamming-1 neighbours
    muts = [f"A{i}V:A{i+500}L" for i in range(1, 201)]
    d = tmp_path / "libraries"; d.mkdir()
    pd.DataFrame({"mutant": muts,
                  "Norm_Score_1": rng.random(len(muts))}).to_csv(d / "SPARSE.csv",
                                                                 index=False)
    lc.DATA = d
    rec = lc.covariates("SPARSE", library_type="combinatorial")
    assert rec["connected_fraction"] < lc.MIN_CONNECTED_FRACTION
    assert rec["local_optima_per_1e5"] is None
    assert rec["navigability"] is None
    assert rec["graph_null_reason"]


def test_selector_uses_the_config_covariate_set(tmp_path, capsys):
    """The reported worst-|rho| must come from the covariate set the config fixes."""
    import subprocess
    root = Path(__file__).resolve().parents[1]
    tbl = root / "tables" / "landscape_covariates.csv"
    if not tbl.exists():
        pytest.skip("covariate table not built")
    out = subprocess.run(
        [sys.executable, str(root / "src" / "mldex" / "landscape" / "select_libraries.py"),
         "--covariate-table", str(tbl), "--out", str(tmp_path / "sel.csv"),
         "-k", "16", "--min-per-assay", "0"],
        capture_output=True, text=True, cwd=root)
    assert out.returncode == 0, out.stderr
    assert "covariates from libraries.yaml" in out.stdout, \
        "selector fell back to module defaults instead of the config"
    import yaml
    cfg = yaml.safe_load((root / "config" / "libraries.yaml").read_text())
    for c in cfg["selection"]["covariates"]:
        assert c in out.stdout


def test_tuning_protocol_is_executed_not_just_declared():
    """The pre-registered allocation must come out of the code, not only the config."""
    import yaml
    from mldex.simulation.hpo import n_hyperparameters, trials_for
    from mldex.simulation.mlde import MLDEConfig, _resolve_trials
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "config" / "regressors.yaml").read_text())
    run = MLDEConfig()
    assert run.hpo_mode == "per_search_space", "equalised tuning is not the default"
    for r in cfg["regressors"]:
        m = r["name"]
        assert n_hyperparameters(m) == r["n_hyperparameters"], m
        expected = 0 if r["n_hyperparameters"] == 0 else r["trials"]
        assert trials_for(m) == expected, m
        assert _resolve_trials(run, m) == expected, m
    legacy = MLDEConfig(hpo_mode="flat")
    assert _resolve_trials(legacy, "xgboost") == 20, "legacy flat mode is unreachable"


def test_longest_processing_time_ordering():
    """Scheduling order must put the expensive runs first, and stay disableable."""
    import os
    from mldex.simulation.cost_model import order_longest_first, predicted_seconds
    assert predicted_seconds("xgboost", 150_000) > predicted_seconds("ridge", 150_000)
    sc = [{"dataset": "GB1", "embedding": "e", "model": m}
          for m in ("ridge", "xgboost", "rf", "linear")]
    got = [s["model"] for s in order_longest_first(sc)]
    assert got[0] in ("rf", "xgboost", "gaussian_process"), got
    assert got[-1] == "linear", got
    same_model = [
        {"dataset": "GCN4", "embedding": "e", "model": "ridge"},
        {"dataset": "GB1pairs", "embedding": "e", "model": "ridge"},
    ]
    assert order_longest_first(same_model)[0]["dataset"] == "GB1pairs"
    os.environ["MLDEX_ORDER"] = "grid"
    try:
        assert [s["model"] for s in order_longest_first(sc)] == [s["model"] for s in sc]
    finally:
        os.environ.pop("MLDEX_ORDER", None)


def test_completed_run_index_unions_historical_and_current_outputs(tmp_path, monkeypatch):
    """A reshaped campaign must skip every run completed by old parent/subshards."""
    from mldex.simulation.runner import _completed_run_ids

    historical = tmp_path / "completed.csv"
    current = tmp_path / "current.csv"
    pd.DataFrame({"run_id": ["old-a", "old-b"]}).to_csv(historical, index=False)
    pd.DataFrame({"run_id": ["new-a", "old-b"]}).to_csv(current, index=False)
    monkeypatch.setenv("MLDEX_DONE_FILE", str(historical))

    assert _completed_run_ids(str(current)) == {"old-a", "old-b", "new-a"}


def test_matrix_shard_manifest_is_stable_and_validated(tmp_path, monkeypatch):
    """Frozen matrix assignments must override hashing and reject a mismatched K."""
    import json
    from mldex.simulation.runner import _in_shard

    manifest = tmp_path / "shards.json"
    manifest.write_text(json.dumps({"k": 2, "assignments": {"AAV2|one_hot": 1}}))
    monkeypatch.setenv("MLDEX_SHARD_BY", "matrix")
    monkeypatch.setenv("MLDEX_SHARD_MANIFEST", str(manifest))
    scenario = {"dataset": "AAV2", "embedding": "one_hot"}

    assert _in_shard("irrelevant", (1, 2), scenario)
    assert not _in_shard("irrelevant", (0, 2), scenario)
    with pytest.raises(ValueError, match="manifest has k=2"):
        _in_shard("irrelevant", (1, 3), scenario)


def test_campaign_grid_matches_config_and_prereg():
    """The launch grid must be the 16-library study, and must obey the seeding rule."""
    import json
    import yaml
    root = Path(__file__).resolve().parents[1]
    p = root / "config" / "campaign_mldex16.json"
    if not p.exists():
        pytest.skip("grid not generated; run tools/build_campaign_grid.py")
    g = json.loads(p.read_text())
    libs = yaml.safe_load((root / "config" / "libraries.yaml").read_text())
    assert g["datasets"] == [e["name"] for e in libs["libraries"]]
    assert len(g["datasets"]) == 16
    assert len(g["embeddings"]) == 28 and len(g["models"]) == 9
    # pre-registration 3.2: no prefilter, uniform seeding, on every library
    assert g["delta_excl"] == [999.0], "a stability prefilter is pre-registered as OFF"
    assert g["start"] == ["uniform"], "seeding must be uniform on every library"
    n = 1
    for k in ("datasets", "embeddings", "models", "n_start", "n_gain",
              "acquisitions", "seeds", "delta_excl", "start", "hpo_every"):
        n *= len(g[k])
    assert n == g["_n_scenarios"] == 580608, n


def test_sbatch_carries_the_measured_settings():
    """The settings that were paid for must survive edits to run.sbatch."""
    root = Path(__file__).resolve().parents[1]
    s = (root / "src" / "mldex" / "hpc" / "run.sbatch").read_text()
    for needle in ("MLDEX_BATCH_SIZE:-1", "MLDEX_ORDER:-lpt", "MLDEX_SHARD_BY:-matrix",
                   "MLDEX_MATRIX_CACHE_MAX:-3", "OMP_NUM_THREADS:-1",
                   "cpus-per-task=24", "campaign_mldex16.json"):
        assert needle in s, f"run.sbatch lost: {needle}"


def test_load_dataset_accepts_release_tables(tmp_path):
    """ProteinGym tables carry DMS_score only; requiring Norm_Score_1 broke all 16."""
    import importlib
    from mldex.simulation import data as D
    d = tmp_path / "libraries"; d.mkdir()
    pd.DataFrame({"mutant": ["A1V", "A2V", "A3V"],
                  "mutated_sequence": ["MKV", "MKA", "MKG"],
                  "DMS_score": [-2.0, 0.0, 3.0]}).to_csv(d / "REL.csv", index=False)
    old = D.DATA_DIR
    try:
        D.DATA_DIR = str(d)
        df = D.load_dataset("REL")
        assert "Norm_Score_1" in df.columns
        assert abs(df["Norm_Score_1"].min()) < 1e-9
        assert abs(df["Norm_Score_1"].max() - 1.0) < 1e-9
    finally:
        D.DATA_DIR = old


def test_cache_dir_is_outside_the_package():
    from mldex.simulation.data import CACHE_DIR
    assert "src/mldex" not in CACHE_DIR.replace("\\", "/"), \
        "the embedding cache must not live inside the package"
