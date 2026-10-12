# MLDEx - Generate per-protein MSAs for the evolutionary embeddings (MSA-Transformer,
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""Generate per-protein MSAs for the evolutionary embeddings (MSA-Transformer,
Tranception/retrieval) without a local sequence database, via the public
ColabFold MMseqs2 API. Output: <MLDEX_MSA_DIR>/<dataset>.a3m.

Network + CPU only (no GPU). Writes to NVME by default to avoid the full root disk.
"""
import io
import os
import sys
import tarfile
import time

import pandas as pd

# Reuse the loader's DATA_DIR rather than recomputing one. This module had its own,
# rooted at the PACKAGE (src/mldex/Data/Protein_Gym_Datasets), which exists nowhere -- so
# every encoder needing the wild-type sequence (prosst, venus_rem, and every site:/delta:
# variant) failed with FileNotFoundError and was recorded as a skip on the cluster.
from .data import DATA_DIR  # noqa: E402
# Same story as DATA_DIR: this pointed inside the package. Defer to the one resolver.
from .structures import MSA_DIR  # noqa: E402,F401
COLABFOLD_HOST = "https://api.colabfold.com"


def wt_sequence(dataset):
    """WT protein sequence: prefer a stored protein_sequence column, else revert
    the first variant's substitutions on its mutated sequence."""
    df = pd.read_csv(os.path.join(DATA_DIR, f"{dataset}.csv"))
    for col in ("protein_sequence", "Protein_Sequence"):
        if col in df.columns and df[col].notna().any():
            return str(df[col].dropna().iloc[0]).strip()
    seq_col = "mutated_sequence" if "mutated_sequence" in df.columns else df.columns[1]
    seq = list(str(df[seq_col].iloc[0]))
    for m in str(df["mutant"].iloc[0]).split(":"):
        pos = int(m[1:-1]) - 1
        if 0 <= pos < len(seq):
            seq[pos] = m[0]
    return "".join(seq)


def run_mmseqs2(sequence, mode="env", poll=5.0, timeout=1800):
    """Submit one sequence to the ColabFold MMseqs2 API; return merged a3m text."""
    import requests
    headers = {"User-Agent": "mldex-msa/1.0"}

    def post(path, **data):
        return requests.post(f"{COLABFOLD_HOST}/{path}", data=data, headers=headers, timeout=120)

    res = post("ticket/msa", q=f">query\n{sequence}", mode=mode).json()
    tid = res.get("id")
    if not tid:
        raise RuntimeError(f"MMseqs2 submit failed: {res}")
    t0 = time.time()
    while True:
        st = requests.get(f"{COLABFOLD_HOST}/ticket/{tid}", headers=headers, timeout=120).json()
        s = st.get("status")
        if s == "COMPLETE":
            break
        if s in ("ERROR", "MAINTENANCE", "UNKNOWN"):
            raise RuntimeError(f"MMseqs2 status={s}")
        if time.time() - t0 > timeout:
            raise TimeoutError("MMseqs2 timed out")
        time.sleep(poll)
    blob = requests.get(f"{COLABFOLD_HOST}/result/download/{tid}", headers=headers, timeout=600).content
    a3ms = []
    with tarfile.open(fileobj=io.BytesIO(blob)) as t:
        for m in t.getmembers():
            if m.name.endswith(".a3m"):
                a3ms.append(t.extractfile(m).read().decode(errors="ignore"))
    if not a3ms:
        raise RuntimeError("no .a3m in MMseqs2 result")
    return "\n".join(a3ms)


def generate_msa(dataset, force=False):
    os.makedirs(MSA_DIR, exist_ok=True)
    out = os.path.join(MSA_DIR, f"{dataset}.a3m")
    if os.path.exists(out) and not force:
        print(f"[msa] {dataset}: exists ({out})")
        return out
    seq = wt_sequence(dataset)
    print(f"[msa] {dataset}: WT |seq|={len(seq)} -> querying ColabFold MMseqs2 ...", flush=True)
    a3m = run_mmseqs2(seq)
    with open(out, "w") as f:
        f.write(a3m)
    n = sum(1 for line in a3m.splitlines() if line.startswith(">"))
    print(f"[msa] {dataset}: {n} sequences -> {out}", flush=True)
    return out


def read_a3m(path, max_seqs=256):
    """Read an a3m as (headers, seqs); drop insertions (lowercase); subsample."""
    headers, seqs, h, buf = [], [], None, []
    with open(path) as f:
        for line in f:
            line = line.rstrip()
            if line.startswith(">"):
                if h is not None:
                    headers.append(h); seqs.append("".join(buf))
                h, buf = line[1:], []
            else:
                buf.append("".join(c for c in line if not c.islower()))
        if h is not None:
            headers.append(h); seqs.append("".join(buf))
    if len(seqs) > max_seqs:
        import random
        idx = [0] + random.Random(0).sample(range(1, len(seqs)), max_seqs - 1)
        headers = [headers[i] for i in idx]; seqs = [seqs[i] for i in idx]
    return headers, seqs


def main(argv=None):
    datasets = argv or ["YAP1", "RASK", "GFP", "PHOT"]
    for ds in datasets:
        try:
            generate_msa(ds)
        except Exception as e:
            print(f"[msa] {ds}: FAILED ({type(e).__name__}: {e})", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
