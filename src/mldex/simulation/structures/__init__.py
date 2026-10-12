# MLDEx - Where the structure encoders look for their inputs
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Where the structure encoders look for their inputs.

Only the path logic lives in the package; the structures themselves live under `data/`,
which is gitignored and staged from ProteinGym's AF2 archive (MD5 in config/libraries.yaml).

Paths default to the repository's `data/structures`, flat, one file per library named after
the library rather than after its ProteinGym accession -- `GB1.pdb`, not
`SPG1_STRSG_Wu_2016.pdb` -- because every other config key in this project is the short name.

Override with MLDEX_PDB_DIR / MLDEX_MSA_DIR; the legacy MLDEX_* spellings are still
honoured, since the predecessor's runbooks export those.
"""
import os

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))


def _dir(name: str, default: str) -> str:
    return os.environ.get(f"MLDEX_{name}",
                          os.environ.get(f"MLDEX_{name}", default))


PDB_DIR = _dir("PDB_DIR", os.path.join(_REPO, "data", "structures"))
CIF_DIR = _dir("CIF_DIR", os.path.join(_REPO, "data", "structures", "cif"))
MSA_DIR = _dir("MSA_DIR", os.path.join(_REPO, "data", "structures", "msa"))


def pdb_path(dataset):
    return os.path.join(PDB_DIR, f"{dataset}.pdb")


def cif_path(dataset):
    return os.path.join(CIF_DIR, f"{dataset}.cif")


_MSA_EXTS = (".a3m", ".a2m", ".fasta", ".fa")


def msa_path(dataset):
    """First existing MSA for `dataset`, trying each accepted extension.

    ProteinGym ships `.a2m`; AlphaFold-derived MSAs are `.a3m`. The two differ only in how
    insertions relative to the query are encoded, and every consumer here reads sequences
    rather than the insertion coding -- but renaming one to the other would assert an
    equivalence that is not exactly true, so both are probed instead. Falls back to the
    .a3m name so a missing-file error still says what it was looking for.
    """
    for ext in _MSA_EXTS:
        cand = os.path.join(MSA_DIR, f"{dataset}{ext}")
        if os.path.exists(cand):
            return cand
    return os.path.join(MSA_DIR, f"{dataset}.a3m")
