# MLDEx - Shared plotting style and project-wide constants for the BIB submission package
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Shared plotting style and project-wide constants for the BIB submission package.

Every figure script imports from here so that the whole paper is one visual system.

House rules (Briefings in Bioinformatics / OUP):
  * colour-blind-safe palettes only (Okabe-Ito for categorical, crest/rocket for continuous)
  * one sans-serif family, 7-8 pt
  * grid lines <= 0.4 pt light grey, no chartjunk, no 3D, no dual axes
  * panel letters bold lowercase, top-left
  * constrained_layout everywhere
  * export vector PDF + 600 dpi PNG (+ TIFF on request)
  * single column 89 mm, double column 183 mm
  * readable in greyscale and at 50 % zoom

Notes:
    - The ESM-C and SLAE arms were executed after the main campaign and written to their
      own
    - shard files rather than appended to the master. They are at the block's design
      cell for
    - cell -- same stability threshold, seeding rule, tuning cadence and factor levels
      -- so
    - they are first-class representations, not an extension, and are concatenated at
      load.
    - representation families, used for colour coding and for the grouped forest plot
    - pretty labels for axis ticks (kept short so 24 rows still fit a 183 mm figure)
    - cycle budget of the simulated campaign
    - these are the design values of each encoder for a variant of length L.
    - A second, redundant channel for the representation families. Two of the seven --
    - relative luminance, so they are the same grey. Where family is carried by colour
      ALONE
    - and not also by an axis position (Figure 7), marker shape has to carry it too, or
      the
    - figure is unreadable in greyscale exactly where the audit says it is
    - Type scale. Nature-style figures are read at print size, so nothing goes below 7
      pt
    - and the values that carry the argument are larger than the scaffolding around
      them.
    - The campaign's n_start = 3000 stratum is not a balanced factorial block: it was
      run on
    - GFP and, partially, PHOT, but not on YAP1 or RASK. Pooling it with the other
      levels
    - difficulty. The analysis is restricted throughout to n_start <= 1000, which is
      fully
    - Display names. The manuscript says representation / regressor / assay batch size /
    - initial set size / library; the run log's columns say embedding / model / n_gain /
    - n_start / dataset. Every figure that prints a factor name goes through this map,
      so an
    - axis label cannot disagree with the text that describes it -- which matters more
      now
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns  # noqa: F401  - importing registers crest/rocket/vlag/mako colormaps

ROOT = Path(__file__).resolve().parents[3]
MASTER_CSV = ROOT / "mldex" / "results" / "mldex_master.csv"
EXTRA_CSVS = [ROOT / "mldex" / "results" / "mldex_esmc.csv",
              ROOT / "mldex" / "results" / "mldex_slae.csv"]
DERIVED = ROOT / "results" / "derived"
TABLES = ROOT / "results" / "tables"
NUMBERS_JSON = ROOT / "results" / "numbers.json"
# Figures land next to the manuscript when a manuscript tree is present and in the
# repository's own figures/ otherwise, so a fresh clone that carries no manuscript still
# builds every figure. MLDEX_FIG_DIR overrides both.
_FIG_ROOT = os.environ.get("MLDEX_FIG_DIR")
if _FIG_ROOT:
    FIG_MAIN, FIG_SI = Path(_FIG_ROOT) / "main", Path(_FIG_ROOT) / "si"
    TAB_SI = Path(_FIG_ROOT) / "si_tables"
elif (ROOT / "manuscript" / "paper").is_dir():
    FIG_MAIN = ROOT / "manuscript" / "paper" / "figures"
    FIG_SI = ROOT / "manuscript" / "supplementary" / "figures"
    TAB_SI = ROOT / "manuscript" / "supplementary" / "tables"
else:
    FIG_MAIN, FIG_SI = ROOT / "figures" / "main", ROOT / "figures" / "si"
    TAB_SI = ROOT / "figures" / "si_tables"

RUNS_PARQUET = DERIVED / "runs.parquet"
CYCLES_PARQUET = DERIVED / "cycles.parquet"

for _p in (DERIVED, TABLES, FIG_MAIN, FIG_SI, TAB_SI):
    _p.mkdir(parents=True, exist_ok=True)

DATASETS = ["GFP", "PHOT", "RASK", "YAP1"]

LIBRARY_SIZE = {"GFP": 48_756, "PHOT": 167_372, "RASK": 21_775, "YAP1": 9_735}

DATASET_ORDER = ["GFP", "YAP1", "RASK", "PHOT"]

DATASET_LABEL = {
    "GFP": "GFP",
    "PHOT": "PHOT",
    "RASK": "RASK",
    "YAP1": "YAP1",
}

EMBEDDINGS = [
    "one_hot",
    "blosum45", "blosum50", "blosum62", "blosum80", "blosum90",
    "georgiev", "kidera", "physchem",
    "esm2_t33_650M", "prot_t5", "prost_t5", "ankh_base",
    "saprot_650m", "prosst", "venus_rem",
    "esm_if1", "proteinmpnn_probs",
    "esmc_600m", "slae",
    "site:georgiev", "site:prot_t5", "site:esm2_t33_650M", "site:slae",
    "delta:georgiev", "delta:prot_t5", "delta:esm2_t33_650M", "delta:slae",
]

EMB_FAMILY = {
    "one_hot": "one-hot",
    "blosum45": "substitution matrix", "blosum50": "substitution matrix",
    "blosum62": "substitution matrix", "blosum80": "substitution matrix",
    "blosum90": "substitution matrix",
    "georgiev": "physicochemical", "kidera": "physicochemical",
    "physchem": "physicochemical",
    "esm2_t33_650M": "protein language model", "prot_t5": "protein language model",
    "prost_t5": "protein language model", "ankh_base": "protein language model",
    "saprot_650m": "protein language model", "prosst": "protein language model",
    "venus_rem": "protein language model", "esmc_600m": "protein language model",
    "esm_if1": "structure-based", "proteinmpnn_probs": "structure-based",
    "slae": "structure-based",
    "site:georgiev": "site-restricted", "site:prot_t5": "site-restricted",
    "site:esm2_t33_650M": "site-restricted", "site:slae": "site-restricted",
    "delta:georgiev": "delta (variant - WT)", "delta:prot_t5": "delta (variant - WT)",
    "delta:esm2_t33_650M": "delta (variant - WT)",
    "delta:slae": "delta (variant - WT)",
}

FAMILY_ORDER = [
    "one-hot",
    "substitution matrix",
    "physicochemical",
    "protein language model",
    "structure-based",
    "site-restricted",
    "delta (variant - WT)",
]

EMB_LABEL = {
    "one_hot": "one-hot",
    "blosum45": "BLOSUM45", "blosum50": "BLOSUM50", "blosum62": "BLOSUM62",
    "blosum80": "BLOSUM80", "blosum90": "BLOSUM90",
    "georgiev": "Georgiev", "kidera": "Kidera", "physchem": "physchem",
    "esm2_t33_650M": "ESM-2 650M", "prot_t5": "ProtT5", "prost_t5": "ProstT5",
    "ankh_base": "Ankh-base", "saprot_650m": "SaProt 650M", "prosst": "ProSST",
    "venus_rem": "VenusREM",
    "esmc_600m": "ESM-C 600M",
    "esm_if1": "ESM-IF1", "proteinmpnn_probs": "ProteinMPNN", "slae": "SLAE",
    "site:georgiev": "site:Georgiev", "site:prot_t5": "site:ProtT5",
    "site:esm2_t33_650M": "site:ESM-2", "site:slae": "site:SLAE",
    "delta:georgiev": "delta:Georgiev", "delta:prot_t5": "delta:ProtT5",
    "delta:esm2_t33_650M": "delta:ESM-2", "delta:slae": "delta:SLAE",
}

MODELS = [
    "linear", "ridge", "elastic_net", "svr", "rf",
    "lightgbm", "xgboost", "gaussian_process", "mlp",
]

MODEL_LABEL = {
    "linear": "linear", "ridge": "ridge", "elastic_net": "elastic net",
    "svr": "SVR", "rf": "RF", "lightgbm": "LightGBM", "xgboost": "XGBoost",
    "gaussian_process": "GP", "mlp": "MLP",
}

MODEL_FAMILY = {
    "linear": "linear", "ridge": "linear", "elastic_net": "linear",
    "svr": "kernel", "gaussian_process": "kernel",
    "rf": "tree ensemble", "lightgbm": "tree ensemble", "xgboost": "tree ensemble",
    "mlp": "neural network",
}

N_START = [100, 200, 500, 1000, 3000]
N_GAIN = [10, 20, 50, 100]
ACQUISITIONS = ["greedy", "ei", "random"]
ACQ_LABEL = {"greedy": "greedy", "ei": "expected improvement", "random": "random"}
SEEDS = [42, 43, 44]

CONST_FACTORS = {"delta_excl": 0.5, "start": "ddg", "hpo_every": 5}

MAX_CYCLES = 40

EMB_DIM_NOTE = "see results/tables/embedding_dimensions.csv"

OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
}
OKABE_ITO_CYCLE = [
    OKABE_ITO["blue"], OKABE_ITO["orange"], OKABE_ITO["green"],
    OKABE_ITO["vermillion"], OKABE_ITO["purple"], OKABE_ITO["sky"],
    OKABE_ITO["yellow"], OKABE_ITO["black"],
]

ACQ_COLOR = {
    "greedy": OKABE_ITO["blue"],
    "ei": OKABE_ITO["orange"],
    "random": "#7f7f7f",
}

FAMILY_COLOR = {
    "one-hot": OKABE_ITO["black"],
    "substitution matrix": OKABE_ITO["sky"],
    "physicochemical": OKABE_ITO["green"],
    "protein language model": OKABE_ITO["blue"],
    "structure-based": OKABE_ITO["vermillion"],
    "site-restricted": OKABE_ITO["orange"],
    "delta (variant - WT)": OKABE_ITO["purple"],
}

FAMILY_MARKER = {
    "one-hot": "o",
    "substitution matrix": "s",
    "physicochemical": "^",
    "protein language model": "o",
    "structure-based": "D",
    "site-restricted": "v",
    "delta (variant - WT)": "P",
}

MODEL_FAMILY_COLOR = {
    "linear": OKABE_ITO["sky"],
    "kernel": OKABE_ITO["green"],
    "tree ensemble": OKABE_ITO["blue"],
    "neural network": OKABE_ITO["vermillion"],
}

DATASET_COLOR = {
    "GFP": OKABE_ITO["blue"],
    "YAP1": OKABE_ITO["green"],
    "RASK": OKABE_ITO["orange"],
    "PHOT": OKABE_ITO["vermillion"],
}

EFFECT_FAMILY_COLOR = {
    "acquisition policy": OKABE_ITO["vermillion"],
    "batch size (nGain)": OKABE_ITO["orange"],
    "initial set (nStart)": OKABE_ITO["purple"],
    "library": "#555555",
    "representation": OKABE_ITO["blue"],
    "regressor": OKABE_ITO["green"],
}

SEQ_CMAP = "crest"
DIV_CMAP = "vlag"
GREY = "#7f7f7f"
LIGHT_GREY = "#d9d9d9"

MM = 1.0 / 25.4
W1 = 88 * MM
W15 = 120 * MM
W2 = 180 * MM

FS_TICK = 8
FS_LABEL = 9
FS_TITLE = 9.5
FS_LEGEND = 8
FS_PANEL = 11
FS_SMALL = 7
FS_ANNOT = 8


def apply_style() -> None:
    """Install the house rcParams. Call once at the top of every figure script."""
    mpl.rcParams.update({
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.h_pad": 0.05,
        "figure.constrained_layout.w_pad": 0.05,
        "figure.constrained_layout.hspace": 0.03,
        "figure.constrained_layout.wspace": 0.03,
        "figure.dpi": 200,
        "figure.facecolor": "white",
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "Liberation Sans",
                            "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "font.size": FS_TICK,
        "axes.titlesize": FS_TITLE,
        "axes.titleweight": "regular",
        "axes.titlepad": 4.0,
        "axes.labelsize": FS_LABEL,
        "axes.labelpad": 2.5,
        "xtick.labelsize": FS_TICK,
        "ytick.labelsize": FS_TICK,
        "legend.fontsize": FS_LEGEND,
        "legend.frameon": False,
        "legend.handlelength": 1.5,
        "legend.handletextpad": 0.5,
        "legend.borderpad": 0.2,
        "legend.labelspacing": 0.35,
        "legend.columnspacing": 1.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.prop_cycle": mpl.cycler(color=OKABE_ITO_CYCLE),
        "grid.color": LIGHT_GREY,
        "grid.linewidth": 0.5,
        "grid.alpha": 1.0,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "lines.linewidth": 1.4,
        "lines.markersize": 4.0,
        "lines.solid_capstyle": "round",
        "errorbar.capsize": 0,
        "patch.linewidth": 0.7,
    })


def panel_label(ax, letter: str, dx: float = -0.055, dy: float = 1.04, **kw) -> None:
    """Bold lowercase panel letter, top-left, in axes coordinates."""
    ax.text(dx, dy, letter, transform=ax.transAxes,
            fontsize=FS_PANEL, fontweight="bold", va="bottom", ha="left", **kw)


def fig_panel_label(fig, letter: str, x: float, y: float, **kw) -> None:
    """Panel letter placed in figure coordinates, for panels built from raw axes."""
    fig.text(x, y, letter, fontsize=FS_PANEL, fontweight="bold", va="top", ha="left", **kw)


def panel_labels_outer(fig, axes, letters, y: float | None = None,
                       dx: float = 0.0, dy: float = 0.012) -> None:
    """Put each panel letter at the top-left of its own panel, tick labels included.

    Anchoring to the axes edge alone leaves the letter floating inside the block,
    because long y tick labels stick out well to the left of the axes. Measuring the
    tight bounding box after a draw puts the letter where a reader expects it.

    Each letter takes the top of *its own* panel by default. Passing a single shared
    `y` stacks every letter on one line, which is only correct for a single row.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    for ax, letter in zip(axes, letters):
        bb = ax.get_tightbbox(renderer).transformed(inv)
        ytop = min(bb.y1 + dy, 0.999) if y is None else y
        fig.text(max(bb.x0 + dx, 0.002), ytop, letter, fontsize=FS_PANEL,
                 fontweight="bold", va="top", ha="left")


def savefig(fig, stem: str, si: bool = False, tiff: bool = False, dpi: int = 600) -> None:
    """Write <stem>.pdf (vector) and <stem>.png (600 dpi); optionally .tiff."""
    out = FIG_SI if si else FIG_MAIN
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.pdf")
    fig.savefig(out / f"{stem}.png", dpi=dpi)
    if tiff:
        fig.savefig(out / f"{stem}.tiff", dpi=dpi, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def preview(fig, stem: str, dpi: int = 220) -> Path:
    """PNG preview used at the figure approval checkpoint. High enough dpi that
    overlapping text is visible rather than mushed together."""
    out = ROOT / "results" / "previews"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{stem}.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def light_grid(ax, axis: str = "y") -> None:
    ax.grid(True, axis=axis, color=LIGHT_GREY, linewidth=0.5, zorder=0)


def despine(ax, left: bool = False, bottom: bool = False) -> None:
    for s, off in (("left", left), ("bottom", bottom)):
        ax.spines[s].set_visible(not off)


def dedupe_labels(ys, min_gap: float):
    """Nudge a set of label y-positions apart so annotations never sit on top of one
    another. Returns positions in the same order, spread by at least `min_gap`."""
    order = np.argsort(ys)
    placed = np.array(ys, dtype=float).copy()
    last = -np.inf
    for i in order:
        if placed[i] < last + min_gap:
            placed[i] = last + min_gap
        last = placed[i]
    return placed


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}"


def wilson_ci(k, n, z: float = 1.959963984540054):
    """Wilson score interval for a binomial proportion. Vectorised over array input."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = k / n
        denom = 1.0 + z * z / n
        centre = (p + z * z / (2 * n)) / denom
        half = (z / denom) * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        lo = np.clip(centre - half, 0.0, 1.0)
        hi = np.clip(centre + half, 0.0, 1.0)
    lo = np.where(n > 0, lo, np.nan)
    hi = np.where(n > 0, hi, np.nan)
    return lo, hi


def cohens_h(p1, p2):
    """Effect size for a difference of two proportions."""
    p1 = np.clip(np.asarray(p1, dtype=float), 0.0, 1.0)
    p2 = np.clip(np.asarray(p2, dtype=float), 0.0, 1.0)
    return 2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2))


def write_numbers(update: dict, population: str, path: Path = NUMBERS_JSON) -> None:
    """Merge key -> value pairs into results/numbers.json under a population namespace.

    Every key is stored as ``<population>.<key>``. v2 shipped a wrong headline number
    because two stages wrote the same bare key from different populations (the full
    campaign and the balanced block) and the later merge did not overwrite the earlier
    one. Namespacing makes that class of error impossible: a consumer must state which
    population it wants.

    Recognised populations:
      full      - all QC-passing runs, every n_start level
      block     - the balanced analysis block, n_start <= PRIMARY_NSTART_MAX
      design    - facts about the design itself, population-independent
    """
    if population not in {"full", "block", "design"}:
        raise ValueError(f"unknown population {population!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    cur = json.loads(path.read_text()) if path.exists() else {}
    for k, v in update.items():
        cur[f"{population}.{k}"] = v
    path.write_text(json.dumps(dict(sorted(cur.items())), indent=2, default=float) + "\n")


def numbers(population: str | None = "block") -> dict:
    """Read results/numbers.json. With a population, returns that namespace unprefixed."""
    cur = json.loads(NUMBERS_JSON.read_text())
    if population is None:
        return cur
    pre = f"{population}."
    return {k[len(pre):]: v for k, v in cur.items() if k.startswith(pre)}


PRIMARY_NSTART_MAX = 1000
N_START_PRIMARY = [n for n in N_START if n <= PRIMARY_NSTART_MAX]


def load_runs(balanced: bool = True):
    """Run-level frame. Restricted to the balanced block unless balanced=False."""
    import pandas as pd
    df = pd.read_parquet(RUNS_PARQUET)
    if balanced:
        df = df[df["n_start"] <= PRIMARY_NSTART_MAX].reset_index(drop=True)
    return df


def load_cycles(columns=None, balanced: bool = True):
    """Cycle-level frame, restricted to the same block as load_runs()."""
    import pandas as pd
    cols = None if columns is None else sorted(set(columns) | {"run_id"})
    df = pd.read_parquet(CYCLES_PARQUET, columns=cols)
    if balanced:
        keep = set(load_runs(balanced=True)["run_id"])
        df = df[df["run_id"].isin(keep)].reset_index(drop=True)
        if columns is not None:
            df = df[list(columns)]
    return df


DISPLAY_NAME = {
    "embedding": "representation",
    "model": "regressor",
    "n_gain": "assay batch size",
    "n_start": "initial set size",
    "dataset": "library",
    "acquisition": "acquisition policy",
}


def display(name: str) -> str:
    return DISPLAY_NAME.get(name, name)
